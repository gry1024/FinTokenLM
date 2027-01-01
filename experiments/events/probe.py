"""A 5-bit transfer experiment. Every fitted quantity is local to a training fold."""

from __future__ import annotations

import numpy as np
from sample import BASE, date, feed, origins, panel, match

from context.levels import _lloyd, infer
from language.tape import prepare, rolling

# Each arm reads I/P/D. Only carry (direct persistence) needs no fit.
ARMS = {s: "IPD" + s for s in ["W", "shape", "vol", "count", "equal", "target", "Z", "X"]}
ARMS = {"B": "IPD", **ARMS}
for _nested in ("V", "VN", "VNA", "VNAM"):
    ARMS[_nested] = "IPD" + _nested
    ARMS[_nested + "W"] = "IPD" + _nested + "W"
NAMES = list(ARMS) + ["carry"]
LEVELS = dict(I=48, P=16, D=14, W=32, shape=32, vol=32, count=32, equal=32, target=32)
SMALL = ["W", "shape", "vol", "count", "equal", "target"]
PENALTY = 64.0


def settlement(b, ix):
    """Cells with a trade and cells whose closing price changes. Each row covers 60 slots."""
    return settle_counts(b[:, 14:16], ix)


def settle_counts(counts, ix):
    future = counts[ix[:, None] + np.arange(2, 5)].astype(float)
    if np.any(
        (future[:, :, 0] < future[:, :, 1]) | (future[:, :, 0] > 20) | (future[:, :, 1] < 0)
    ):
        raise ValueError("change count must be bounded by occupied slots")
    return future.sum(axis=1) / 60.0


def difference(y):
    return y[:, 0] - y[:, 1]


def scaling(x):
    return x.mean(0, dtype=float), x.std(0, dtype=float).clip(1e-8)


def scale(x, stats):
    mu, sd = stats
    return ((x - mu) / sd).clip(-5.0, 5.0) / np.sqrt(x.shape[1])


def ridge(gram, cov):
    return np.linalg.solve(gram + PENALTY * np.eye(len(cov)), cov)


class SingleTarget:
    """Fit a 5-bit counterfactual specialized for the new outcome in the vocabulary month."""

    def __init__(self, group, m):
        features, outcomes = [], []
        folder = panel.home(group) / "year"
        for s in BASE:
            month = np.datetime64(m, "M")
            with np.load(folder / f"{s}-{month - 4}.npz") as z:
                b, t = z["b"], z["t"]
                unit = panel.scale(b)
            with np.load(folder / f"{s}-{month - 3}.npz") as z:
                b, t = np.vstack([b[-372:], z["b"]]), np.r_[t[-372:], z["t"]]
            ix = np.flatnonzero((t >= date(m, -3)) & (t + 3900 <= date(m, -2)))
            features.append(prepare(b, t, unit)[0][ix])
            outcomes.append(difference(settlement(b, ix)))
        raw = np.vstack(features)
        self.stats = scaling(raw)
        x, y = scale(raw, self.stats), np.concatenate(outcomes)
        xm, ym = x.mean(0), y.mean()
        self.beta = ridge(x.T @ x - len(x) * np.outer(xm, xm), x.T @ (y - ym))
        self.intercept = ym - xm @ self.beta
        levels = _lloyd(x @ self.beta + self.intercept)
        self.cuts = (levels[1:] + levels[:-1]) / 2
        self.n = len(y)

    def encode(self, x):
        p = scale(x, self.stats) @ self.beta + self.intercept
        return np.searchsorted(self.cuts, p)


def continuous(b, u, ix):
    v, n, activity, moves = [], [], [], []
    for k in [1, 3, 12, 72]:
        rv = np.sqrt((rolling(b[:, 11].astype(float) ** 2, k)[ix] / k).clip(0))
        num = rolling(b[:, 4], k)[ix] / k
        v.extend([np.log1p(rv), np.log1p(rv / u[0])])
        n.extend([np.log1p(num), np.log1p(num / u[2])])
        activity.append(rolling(b[:, 14], k)[ix] / (20 * k))
        moves.append(rolling(b[:, 15], k)[ix] / (20 * k))
    return {name: np.column_stack(cols) for name, cols in zip("VNAM", [v, n, activity, moves])}


def splits(name):
    # A whole named code gets a single category. Continuous groups use single capital letters.
    extra = ARMS[name][3:]
    return ["I", "P", "D"] + ([extra] if extra in LEVELS else list(extra))


class Probe:
    def __init__(self, group, m):
        self.lex = panel.lexicon(group, m)
        self.book = {}
        for key in ("vol", "count"):
            with np.load(panel.home(group) / "combination" / m / (key + ".npz")) as z:
                self.book[key] = dict(z)
        self.special = SingleTarget(group, m)
        rows, y = [], []
        for s in BASE:
            b, t, u = feed(group, s, m, train=True)
            ix = origins(t, m, train=True)
            rows.append(self.features(b, t, u, ix))
            y.append(difference(settlement(b, ix)))
        self.scale_n, self.lam = self.attenuation(group, m, rows, y)
        raw = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
        del rows
        self.fit(raw, np.concatenate(y))

    def attenuation(self, group, m, rows, y):
        # Within each matched pair p_B is constant, hence delta p* = lambda * delta p.
        n = 0
        numerator, denominator = np.zeros((2, len(SMALL)))
        for fold in [0, 1]:
            half = rows[fold::2]
            raw = {k: np.concatenate([row[k] for row in half]) for k in half[0]}
            self.fit(raw, np.concatenate(y[fold::2]))
            del raw
            for s in BASE[1 - fold :: 2]:
                b, t, u = feed(group, s, m, train=True)
                for j in [-2, -1]:
                    use = np.flatnonzero((t >= date(m, j)) & (t + 1200 <= date(m, j + 1)))
                    pairs, _, _ = match(b, t, u, use)
                    if not len(pairs):
                        continue
                    opt = use[pairs.ravel()]
                    pred, _ = self.predict(b, t, u, opt)
                    ytrue = difference(settlement(b, opt))
                    dp = (pred[0::2] - pred[1::2])[:, [NAMES.index(arm) for arm in SMALL]]
                    dy = ytrue[0::2] - ytrue[1::2]
                    numerator += dp.T @ dy
                    denominator += np.sum(dp**2, axis=0)
                    n += len(pairs)
        return n, np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
        ).clip(0, 1)

    def features(self, b, t, u, ix):
        x, k, _, codes = prepare(b, t, u)
        x, k = x[ix], k[ix]
        _, _, z, w, shape = self.lex.encode(x, k)
        i, p, d = codes[ix].T
        obs = continuous(b, u, ix)
        carry = obs["A"][:, 2] - obs["M"][:, 2]
        features = dict(
            I=i,
            P=p,
            D=d,
            W=w,
            shape=shape,
            target=self.special.encode(x),
            equal=np.floor(carry * 32 + 1e-8).clip(0, 31).astype(int),
            Z=z,
            X=x,
            **obs,
        )
        for key, spec in self.book.items():
            features[key] = infer(spec, x)[0]
        return features

    def matrix(self, raw):
        values = np.empty((len(raw["I"]), self.width))
        for key, cols in self.cols.items():
            values[:, cols] = (
                np.eye(LEVELS[key])[raw[key]]
                if key in LEVELS
                else scale(raw[key], self.stats[key])
            )
        return values

    def fit(self, raw, y):
        self.stats, self.cols = {}, {}
        self.width = 0
        for key, x in raw.items():
            if key in LEVELS:
                size = LEVELS[key]
            else:
                self.stats[key] = scaling(x)
                size = x.shape[1]
            self.cols[key] = slice(self.width, self.width + size)
            self.width += size
        x = self.matrix(raw)
        n = self.n = len(y)
        mu, ym = x.mean(0), y.mean()
        gram = x.T @ x - n * np.outer(mu, mu)
        cov = x.T @ (y - ym)
        self.beta = np.zeros((self.width, len(ARMS)))
        for j, arm in enumerate(ARMS):
            ids = np.concatenate([np.arange(self.width)[self.cols[k]] for k in splits(arm)])
            self.beta[ids, j] = ridge(gram[np.ix_(ids, ids)], cov[ids])
        self.intercept = ym - mu @ self.beta
        self.support = np.bincount(raw["W"], minlength=32)
        self.rates = np.bincount(raw["W"], weights=y, minlength=32) / self.support.clip(1)

    def predict(self, b, t, u, ix):
        features = self.features(b, t, u, ix)
        pred = (self.matrix(features) @ self.beta + self.intercept).clip(0, 1)
        carry = features["A"][:, 2] - features["M"][:, 2]
        return np.column_stack([pred, carry]), features
