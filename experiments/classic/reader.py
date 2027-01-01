"""Cheap pooled readers with one UTC issue time per row.

No market files are opened. Caller supplies raw (b, t, u), a dictionary and
a volatility control fitted *before* the two estimation months. The same
reader can be reused for any number of transfer panels without refitting.
"""

from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
from context import levels
from engine.market import GATE
from language.tape import clock, prepare, rolling
from scipy.optimize import minimize
from scipy.special import expit

LAGS = (-9, -3, 0)
KINDS = ("w", "shape", "vol", "h")
FEATURES = (
    "rv5",
    "rv15",
    "rv60",
    "rv360",
    "rv1440",
    "n5",
    "n15",
    "n60",
    "n360",
    "n1440",
    "amount",
    "body",
    "jump",
    "with_trades",
    "updates",
    "signed_flow",
    "h_sin",
    "h_cos",
    "h2_sin",
    "h2_cos",
    "h3_sin",
    "h3_cos",
    "weekend",
    "monday",
)
PARAMS = dict(
    objective="binary",
    metric="None",
    verbosity=-1,
    learning_rate=0.07,
    max_bin=127,
    max_depth=4,
    num_leaves=12,
    min_data_in_leaf=512,
    lambda_l2=5.0,
    deterministic=True,
    force_col_wise=True,
    num_threads=2,
    bin_construct_sample_cnt=32768,
    data_random_seed=302,
)
STEPS = 100
REG = 8.0


def month_start(m, delta=0):
    return int((np.datetime64(m, "M") + delta).astype("datetime64[s]").astype("i8"))


def market(raw, ix, lex, specs):
    """Compress common history once. Data beyond the last origin never enters."""
    b, t, u = raw
    ix = np.asarray(ix)
    start, stop = int(ix[0]) - 287, int(ix[-1]) + 1
    if start < 0 or np.any(np.diff(t[start:stop]) != 300):
        raise ValueError("missing 24h history")
    i = ix - start
    b = b[start:stop]
    t = t[start:stop]
    x, candle, a, _ = prepare(b, t, u)
    _, _, _, w, shape = lex.encode(x, candle)
    vol = levels.infer(specs["vol"], x)[0]
    # V1's native X, before its frozen training-month clipping.
    v, _, _, n = a[:, :4].astype("d").T
    scale = (1, 3, 12, 72, 288)
    rv = {k: np.sqrt(np.maximum(rolling(v * v, k), 0) * (12 / k)) for k in scale}
    cols = [np.log(0.1 + rv[k][i]) for k in scale]
    cols.extend(np.log(0.1 + rolling(n, k)[i] / k) for k in scale)
    # The last 16-column slice of X is the 1h state. Use physically
    # meaningful trade coverage and concentration, not price levels or asset IDs.
    cols.extend(x[i, 48 + j] for j in (1, 4, 14, 11, 13, 8))
    cols.extend(clock(t[i]).T)
    short = np.divide(v * v, rv[12] ** 2, out=np.zeros_like(v), where=rv[12] > 1.0e-8)
    speed = (rv[12] + 0.1) / (rv[72] + 0.1)
    return dict(
        t=t[i],
        x=x,
        at=i[:, None] + LAGS,
        z=np.column_stack(cols).astype("f"),
        w=w,
        shape=shape,
        vol=vol,
        short=short.astype("f"),
        speed=speed.astype("f"),
    )


def combine(rows, cuts=None):
    rows = list(rows)
    offset = 0
    for row in rows:
        row["at"] += offset
        offset += len(row["x"])
    d = {k: np.concatenate([row.pop(k) for row in rows]) for k in list(rows[0])}
    if cuts is None:
        cuts = [
            np.quantile(d[k][d["at"][:, -1]], np.arange(1, n) / n)
            for k, n in [("speed", 8), ("short", 4)]
        ]
    d["h"] = (
        4 * np.searchsorted(cuts[0], d.pop("speed")) + np.searchsorted(cuts[1], d.pop("short"))
    ).astype("u1")
    return d, cuts


def design(d, name):
    """Column layouts. H is deterministic from the tree inputs at each time."""
    trunk, _, extra = name.partition("+")
    z = d["z"]
    if trunk == "rv":
        return np.column_stack([z[:, :5], z[:, -8:]]), []
    codes = None
    if extra:
        kind, k = extra[:-1], int(extra[-1])
        if kind == "bag":
            codes = d["w"][d["at"]]
            codes[:, :2].sort(axis=1)
        else:
            codes = d[kind][d["at"][:, -k:]]
    if trunk.startswith("x"):
        n = int(trunk[-1])
        mat = np.empty((len(z), 64 * n + 10 + (codes.shape[1] if extra else 0)), "f")
        for k in range(n):
            mat[:, k * 64 : (k + 1) * 64] = d["x"][d["at"][:, k - n]]
        mat[:, 64 * n : 64 * n + 2] = z[:, 3:5]
        mat[:, 64 * n + 2 : 64 * n + 10] = z[:, -8:]
    elif extra:
        mat = np.empty((len(z), len(FEATURES) + codes.shape[1]), "f")
        mat[:, : len(FEATURES)] = z
    else:
        return z, []
    if extra:
        mat[:, -codes.shape[1] :] = codes
        return mat, list(range(mat.shape[1] - codes.shape[1], mat.shape[1]))
    return mat, []


def logistic(x, y, ids=None):
    """Ridge logistic with one optional categorical variable."""
    mu, sd = x.mean(0, dtype="d"), x.std(0, dtype="d").clip(0.01)
    z = np.clip((x - mu) / sd, -8.0, 8.0)
    y = y.astype(float)
    p = z.shape[1]

    def evaluate(beta):
        f = z @ beta[:p] + beta[-1]
        if ids is not None:
            f += beta[p + ids]
        residual = expit(f) - y
        g = np.empty_like(beta)
        g[:p] = z.T @ residual
        if ids is not None:
            g[p:-1] = np.bincount(ids, weights=residual, minlength=32)
        g[-1] = residual.sum()
        g[:-1] += REG * beta[:-1]
        loss = np.logaddexp(0, (1 - 2 * y) * f).sum() + 0.5 * REG * (beta[:-1] @ beta[:-1])
        return loss, g

    beta0 = np.zeros(p + 1 + (32 if ids is not None else 0))
    beta0[-1] = np.log(y.mean() / (1 - y.mean()))
    res = minimize(
        evaluate, beta0, method="L-BFGS-B", jac=True, options={"ftol": 1.0e-10, "maxiter": 500}
    )
    if not res.success:
        raise RuntimeError(res.message)
    return mu, sd, res.x


def logit(model, x, ids=None):
    mu, sd, beta = model
    z = np.clip((x - mu) / sd, -8.0, 8.0)
    p = z.shape[1]
    eta = z @ beta[:p] + beta[-1]
    if ids is not None:
        eta += beta[p + ids]
    return expit(eta)


def residual_model(d, boundary):
    fit = d["t"] + 3900 <= boundary
    cal = d["t"] >= boundary
    z = np.column_stack([np.ones(len(fit)), d["z"][:, 2:5]])
    lv = np.log(d["target"] * GATE + 0.1)
    beta = np.linalg.lstsq(z[fit], lv[fit], rcond=None)[0]
    return beta, np.sort(lv[cal] - z[cal] @ beta)


TREE_NAMES = (
    "rv",
    "tree",
    *(f"tree+{k}{i}" for i in (1, 3) for k in KINDS),
    "tree+bag3",
    "x1",
    "x1+w1",
    "x3",
    "x3+w3",
)


class Reader:
    def __init__(self, lex, specs):
        self.lex = lex
        self.specs = specs
        self.trees = {}
        self.seconds = {}
        self.bytes = {}

    def train(self, train, boundary, cuts):
        self.n = len(train["t"])
        self.cuts = cuts
        t = time.perf_counter()
        self.har = residual_model(train, boundary)
        self.seconds["har"] = time.perf_counter() - t
        y = train["target"] > 1.0
        z = train["z"]
        self.logits = {}
        for name in ("logit", "logit+w1", "linear"):
            start = time.perf_counter()
            self.logits[name] = logistic(
                z if name == "linear" else z[:, 2:5],
                y,
                train["w"][train["at"][:, -1]] if "+" in name else None,
            )
            self.seconds[name] = time.perf_counter() - start
        for name in TREE_NAMES:
            start = time.perf_counter()
            x, categories = design(train, name)
            data = lgb.Dataset(
                x, label=y.astype("i4"), categorical_feature=categories, free_raw_data=True
            )
            model = lgb.train(PARAMS, data, num_boost_round=STEPS)
            self.seconds[name] = time.perf_counter() - start
            self.bytes[name] = len(model.model_to_string().encode())
            self.trees[name] = model
            del data, x
        return self

    def predict_many(self, markets):
        """Input iterable of (raw, ix), output flattened in asset-major order."""
        d, _ = combine((market(raw, ix, self.lex, self.specs) for raw, ix in markets), self.cuts)
        beta, residual = self.har
        z = d["z"]
        threshold = np.log(GATE + 0.1) - np.column_stack([np.ones(len(z)), z[:, 2:5]]) @ beta
        result = {"har": 1 - np.searchsorted(residual, threshold, side="right") / len(residual)}
        for name, model in self.logits.items():
            result[name] = logit(
                model,
                z if name == "linear" else z[:, 2:5],
                d["w"][d["at"][:, -1]] if "+" in name else None,
            )
        for name, model in self.trees.items():
            x, _ = design(d, name)
            result[name] = model.predict(x, num_threads=2)
            del x
        return result

    def predict(self, raw, ix):
        return self.predict_many([(raw, ix)])


def fit(month, sources, lex, specs):
    """Supply unmodified (b,t,u) per BASE asset, 24h warmup through test month start."""
    start, boundary, stop = [month_start(month, k) for k in (-2, -1, 0)]
    cache = []

    for b, t, u in sources:
        ix = np.flatnonzero((t >= start) & (t + 3900 <= stop))
        row = market((b, t, u), ix, lex, specs)
        amp = (b[:, 11] / u[0]).astype("f")
        row["target"] = levels.hourly_y(amp[:, None], ix)
        cache.append(row)
    data, cuts = combine(cache)
    return Reader(lex, specs).train(data, boundary, cuts)
