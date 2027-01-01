"""Event-probability controls for field_words, using only its two fitting months.

predict(engine, aux, y, test, clock=None) returns flat arrays in test row order.
aux may be [time, asset, 75] or [row, 75] in time-major panel order. y is the
unthresholded RV in historical units, or the first column of the label panel.
Do not pass any test-period outcomes to predict. No files are written.

The continuous model and all word controls learn the same function: probability
of the standardized forecast error exceeding the currently relevant cutoff.
"""

from __future__ import annotations

import numpy as np
from threadpoolctl import threadpool_limits


def _batch(models, x, key):
    return np.concatenate([models.mean(key, x[i : i + 512]) for i in range(0, len(x), 512)])


def _recover(engine, aux, y, clock):
    """Regenerate the two chronological location fits not used in live inference."""
    import lightgbm as lgb

    s = engine.schema
    n = s["train_rows"]
    split = s["split_rows"]
    # The 20-minute grid omits the last three origins before each split, so
    # the last 65-minute label ends strictly before the next interval.
    a, rem = divmod(split["scale"], 7 * 72 - 3)
    if rem or not a or n % a:
        raise ValueError("expected the 20-minute field training calendar")
    x = np.asarray(aux)
    labels = np.asarray(y)
    if x.ndim not in (2, 3) or x.shape[-1] != 75 or (x.ndim == 3 and x.shape[1] != a):
        raise ValueError("expected a time-major training panel with 75 columns")
    if labels.ndim == 3:
        labels = labels[:, :, 0]
    elif labels.ndim == 2 and labels.shape[0] >= n:
        labels = labels[:, 0]
    x = np.asarray(x.reshape(-1, 75)[:n], dtype=np.float32)
    labels = np.asarray(labels.reshape(-1)[:n], dtype=float)
    if len(x) != n or len(labels) != n or np.any(labels < 0) or not np.isfinite(labels).all():
        raise ValueError("need both months of training RV in historical units")
    cal = n - split["calibration"]
    tree = cal - split["tree"]
    early = (15 * 72 - 3) * a
    if tree != 22 * 72 * a or not 0 < early < tree < cal < n:
        raise ValueError("calendar or split size differs from the provided weights")
    if clock is not None:
        t = np.asarray(clock).reshape(-1)
        if len(t) >= n and t[1] == t[0]:
            t = t[::a]
        t = t[: n // a]
        if (
            len(t) != n // a
            or not np.all(np.diff(t[: cal // a]) == 1200)
            or not np.all(np.diff(t[cal // a :]) == 1200)
            or t[cal // a - 1] + 3900 >= t[cal // a]
        ):
            raise ValueError("unexpected or overlapping fitting clock")
    # Same transformation and numeric hyperparameters as field_words.train.
    levels = np.maximum(x[:, s["anchor_ix"]].astype(float), 0.04)
    anchor = np.prod(levels ** [0.1, 0.35, 0.25, 0.15, 0.15], axis=1)
    h = np.empty((n, 78), "f")
    h[:, :75] = x
    h[:, :33] = np.log(np.maximum((x[:, :33] + 0.1) / anchor[:, None], 0.001))
    for j in s["log_ix"]:
        h[:, j] = np.log1p(np.maximum(0, h[:, j]))
    h[:, 75] = np.log(anchor)
    delta = np.log((labels + 0.1) / (anchor + 0.1))
    params = dict(
        objective="regression",
        learning_rate=0.05,
        num_leaves=12,
        max_depth=5,
        min_data_in_leaf=165,
        lambda_l2=9.0,
        lambda_l1=0.05,
        max_bin=63,
        feature_fraction=0.75,
        bagging_fraction=0.75,
        bagging_freq=1,
        num_threads=2,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        metric="None",
        histogram_pool_size=40,
    )
    predictions = []
    for stop, block in [(early, slice(tree, cal)), (cal, slice(cal, n))]:
        out = []
        for seed in (915, 732):
            data = lgb.Dataset(h[:stop, :76], label=delta[:stop])
            m = lgb.train(dict(params, seed=seed), data, num_boost_round=100)
            out.append(m.predict(h[block, :76], num_threads=2))
            del data, m
        predictions.append(np.mean(out, axis=0))
    adj = np.concatenate(predictions)
    z = h[tree:].copy()
    del h
    sigma = np.maximum(0.08, _batch(engine, z[:, :76], "scale"))
    z[:, 76] = np.log(sigma)
    z[:, 77] = adj
    errors = (delta[tree:] - adj) / sigma
    k = cal - tree
    order = np.argsort(errors[k:])
    # A stale asset order, wrong units, or mismatched training data fail here.
    np.testing.assert_allclose(np.sort(errors[k:]), engine.res, rtol=2e-7, atol=2e-7)
    np.testing.assert_allclose(z[:k].std(0), engine.sd, rtol=2e-6, atol=2e-7)
    return z[:k], z[k:][order], errors[:k], a


def _standardize(t, c, v):
    def transform(source, *others):
        mean = source.mean(0, dtype=float)
        sd = np.maximum(source.std(0, dtype=float), 1e-5)
        return [np.clip((x - mean) / sd, -5, 5).astype("f") for x in others]

    c, v = transform(t, c, v)
    c, v = transform(c, c, v)
    return [np.column_stack([np.ones(len(x)), x]) for x in (c, v)]


def _suffix(matrix, index):
    # For each query i, sum calibration features with error strictly above z_i.
    out = np.empty((len(matrix) + 1, matrix.shape[1]), float)
    out[-1] = 0.0
    np.cumsum(matrix[::-1], axis=0, dtype=float, out=out[-2::-1])
    return out[index]


def _pool(a, b, index, prior, width):
    # Hard IDs. Calibration rows are already sorted by residual.
    tail = np.empty(len(b))
    for j in range(width):
        sample = np.flatnonzero(a == j)
        mask = b == j
        past = np.searchsorted(sample, index[mask], side="left")
        tail[mask] = (len(sample) - past + 25 * prior[mask]) / (len(sample) + 25)
    return tail


class _Continuous:
    """Ridge for every residual cutoff. Fit on the calibration month only."""

    def __init__(self, t, c, v, index, prior):
        self.c, self.v = _standardize(t, c, v)
        self.index = index
        self.inv = np.linalg.inv(self.c.T @ self.c + 25 * np.eye(self.c.shape[1]))
        rhs = _suffix(self.c, index)
        rhs[:, 0] += 25 * prior
        self.w = rhs @ self.inv.T
        self.p = np.sum(self.v * self.w, axis=1)

    def add(self, c, v):
        # Exact joint fit of [continuous, extra basis] using a Schur complement.
        center = c.mean(0)
        c = c - center
        v = v - center
        cross = self.c.T @ c
        projection = self.inv @ cross
        gram = c.T @ c - cross.T @ projection + 25 * np.eye(c.shape[1])
        rhs = _suffix(c, self.index) - self.w @ cross
        beta = np.linalg.solve(gram, rhs.T).T
        return self.p + np.sum((v - self.v @ projection) * beta, axis=1)


def _predict(engine, aux, y, test, clock):
    from sklearn.tree import DecisionTreeRegressor

    t, c, target, nassets = _recover(engine, aux, y, clock)
    x = np.asarray(test, dtype="f")
    if x.ndim not in (2, 3) or x.shape[-1] != 75 or not x.size:
        raise ValueError("expected a test matrix with 75 columns")
    x = x.reshape(-1, 75)
    ctx = [engine.context(x[i : i + 512]) for i in range(0, len(x), 512)]
    v, mu, sigma = [np.concatenate(rows) for rows in zip(*ctx)]
    direct = _batch(engine, x, "direct")
    cutoff = (np.log(engine.gate + 0.1) - mu) / sigma
    index = np.searchsorted(engine.res, cutoff, side="right")
    p0 = (len(engine.res) - index + 0.5) / (len(engine.res) + 1)
    base = _Continuous(t, c, v, index, p0)
    u = target[:, None]
    labels = np.column_stack(
        [
            u > np.array([-1.5, -0.8, -0.4, 0, 0.4, 0.8, 1.4, 2.0, 3.0]),
            u.clip(-2, 2) * 0.35,
            np.abs(u).clip(0, 2) * 0.35,
        ]
    )
    shuffle = np.random.default_rng(728).permutation(len(labels))
    # This preserves simultaneous cross-asset shocks and most local dependence.
    shifted = np.roll(np.arange(len(labels)).reshape(-1, nassets), 3 * 72, axis=0).ravel()
    methods = {
        key: []
        for key in ["hard", "pseudo", "shift", "soft_fit", "nested_hard", "nested_soft", "nested_pseudo"]
    }
    seeds = (31, 76, 197, 205, 412, 613)
    if len(engine.books) != len(seeds):
        raise ValueError("expected six field_words books")
    for seed, book in zip(seeds, engine.books):
        a, m = engine.codes(c, book)
        b, q = engine.codes(v, book)
        width = len(book[-1])
        methods["hard"].append(_pool(a, b, index, p0, width))
        eye = np.eye(width)
        methods["nested_hard"].append(base.add(eye[a], eye[b]))
        rhs = _suffix(m, index) + 25 * p0[:, None]
        beta = np.linalg.solve(m.T @ m + 25 * eye, rhs.T).T
        methods["soft_fit"].append((q * beta).sum(1))
        methods["nested_soft"].append(base.add(m, q))
        del m, q
        for key, perm in [("pseudo", shuffle), ("shift", shifted)]:
            tree = DecisionTreeRegressor(
                max_leaf_nodes=24,
                max_depth=8,
                max_features=0.47,
                min_samples_leaf=350,
                random_state=seed,
            )
            tree.fit(t, labels[perm])
            leaves = np.flatnonzero(tree.tree_.children_left < 0)
            a, b = [np.searchsorted(leaves, tree.apply(z)) for z in (c, v)]
            methods[key].append(_pool(a, b, index, p0, len(leaves)))
            if key == "pseudo":
                eye = np.eye(len(leaves))
                methods["nested_pseudo"].append(base.add(eye[a], eye[b]))

    def blend(probability):
        return (direct + np.clip(probability, 0, 1)) / 2

    out = {"global": blend(p0), "continuous": blend(base.p)}
    out.update({k: blend(np.mean(rows, axis=0)) for k, rows in methods.items()})
    # Candidate corrections. Each increment is measured from the same global law.
    for name in ["hard", "soft_fit", "pseudo", "shift", "continuous"]:
        out["add_" + name] = np.clip(out["continuous"] + out[name] - out["global"], 0, 1)
    from exp.clock_checks import calendar_controls

    out.update(calendar_controls(engine, t, c, v, target, nassets, index, p0, direct, base))
    return out


def predict(engine, aux, y, test, clock=None):
    """Return flat P(next buffered hour exceeds gate), without reading test labels."""
    with threadpool_limits(2):
        return _predict(engine, aux, y, test, clock)


def revision_bins(p_control, p_mix, y_event, block=168, draws=4000):
    """All deciles, including neutral revisions. Inputs must be [hour, asset].

    Test the difference of observed minus baseline risk between records moved
    up and down by >=1 percentage point. Synchronized circular blocks preserve
    each hourly cross section. 99.5% intervals account for ten decile comparisons.
    """
    p, h, y = [np.asarray(v, float) for v in (p_control, p_mix, y_event)]
    if (
        p.ndim != 2
        or p.shape != y.shape
        or h.shape != p.shape
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(p + h).all()
        or min(p.min(), h.min()) < 0
        or max(p.max(), h.max()) > 1
    ):
        raise ValueError("expected aligned hourly probabilities and binary outcomes")
    n = len(p)
    rng = np.random.default_rng(20261231)
    starts = rng.integers(n, size=(draws, (n + block - 1) // block))

    def resample(hourly):
        # Reuse the same circular blocks for all groups and fields.
        lengths = np.minimum(block, n - np.arange(starts.shape[1]) * block)
        sums = np.r_[0.0, np.cumsum(np.tile(hourly, 2))]
        return (sums[starts + lengths] - sums[starts]).sum(1)

    d = h - p

    def describe(mask):
        total = int(mask.sum())
        if not total:
            return dict(n=0, event=0, rate=None, baseline=None, revised=None)
        return dict(
            n=total,
            event=int(y[mask].sum()),
            rate=float(y[mask].mean()),
            baseline=float(p[mask].mean()),
            revised=float(h[mask].mean()),
        )

    bands = []
    for j in range(10):
        active = np.minimum((10 * p).astype(int), 9) == j
        up, down = active & (d >= 0.01), active & (d <= -0.01)
        row = dict(
            lo=j / 10,
            hi=(j + 1) / 10,
            up=describe(up),
            down=describe(down),
            neutral=describe(active & ~(up | down)),
            decision="insufficient",
        )
        if up.any() and down.any():
            row["gap"] = row["up"]["rate"] - row["down"]["rate"]
            row["excess"] = row["gap"] - row["up"]["baseline"] + row["down"]["baseline"]

            def errors(mask):
                count = resample(mask.sum(1))
                value = resample(((y - p) * mask).sum(1))
                return np.divide(value, count, out=np.full(draws, np.nan), where=count > 0)

            contrast = errors(up) - errors(down)
            valid = np.isfinite(contrast)
            row["valid_draws"] = int(valid.sum())
            if n >= 2 * block and min(up.sum(), down.sum()) >= 30 and valid.mean() >= 0.95:
                lo, hi = np.quantile(contrast[valid], [0.0025, 0.9975])
                row["ci995"] = [float(lo), float(hi)]
                row["decision"] = "higher" if lo > 0 else "lower" if hi < 0 else "uncertain"
        bands.append(row)
    return bands
