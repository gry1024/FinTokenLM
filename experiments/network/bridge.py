"""Fit an external market correction on disjoint senders. The receiving side has no labels."""

from __future__ import annotations
import numpy as np
from scipy.special import expit, logit
from scipy.linalg import cho_factor, cho_solve
from panel import H, GATE
from dispatch.coding import lloyd
from language.tape import clock


def flat(x):
    return x.reshape(-1, x.shape[-1])


def encode(v, key, profile):
    if key == "summary":
        return v["market"][..., ::5]
    if key in ("x", "z", "market"):
        return v[key]
    if key == "wmean":
        return profile[v["w"]]
    if key == "raw":
        return np.concatenate([v["x"], v["z"], v["market"]], axis=-1)
    if key == "risk_level":
        return v["market"][..., 10:11]
    if key == "simple":
        return v["market"][..., [0, 5, 10, 13, 15, 20]]
    if key == "relative_level":
        return v["market"][..., :1] - v["market"][..., 15:16]
    if key == "random":
        rng = np.random.default_rng(29355)
        u = rng.normal(size=(64, 32))
        code = (v["x"] @ u).argmax(2)
    else:
        code = v[key]
    return np.eye(32, dtype="f")[code]


def aggregate(a, fit):
    """Leave out the current source market at every input time, including lags."""
    if not fit:
        return a.mean(axis=1, dtype=float)
    return (a.sum(1, keepdims=True, dtype=float) - a) / (a.shape[1] - 1)


def sequenced(a, mode, delay=0):
    """Causal current values or first differences; pad is a real 7-day history."""
    stop = len(a) - delay if np.isscalar(delay) else None
    if stop is None:
        ix = np.arange(H, len(a)) - delay
    else:
        ix = np.arange(H - delay, stop)
    a0 = a[ix]
    if mode == "current":
        return flat(a0)
    if mode == "change":
        return flat(a0 - a[ix - 1])
    if mode == "day":
        return flat(a0 - a[ix - 24])
    if mode == "both":
        return np.concatenate([flat(a0), flat(a0 - a[ix - 1])], axis=1)
    if mode in ("change6", "triple"):
        z = a0 - sum(a[ix - k] for k in range(1, 7)) / 6
        if mode == "change6":
            return flat(z)
        return np.concatenate([flat(a0), flat(a0 - a[ix - 1]), flat(z)], axis=1)
    raise KeyError(mode)


def placement(t):
    # Stable historical replacements conditional on hour. All delays are causal.
    rng = np.random.default_rng(73917 + int(t[0] // 86400))
    return 24 * rng.integers(1, 7, size=len(t))


def market_data(v, key, mode, fit, profile, delay=0):
    return sequenced(aggregate(encode(v, key, profile), fit), mode, delay)


def scale(x, y, sd_floor=0.015):
    x, y = np.asarray(x, float), np.asarray(y, float)
    center = x.mean(0)
    sd = x.std(0).clip(sd_floor)
    return ((x - center) / sd).clip(-4.0, 4.0), ((y - center) / sd).clip(-4.0, 4.0)


def local(v, kind="full"):
    h = v["market"].shape[0] - len(v["t"])
    assets = v["market"].shape[1]
    t = v["t"]
    calendar = np.column_stack([clock(t), np.eye(24)[t // 3600 % 24]])
    names = {"full": ("x", "z", "market"), "x": ("x", "market"), "small": ("market",)}[kind]
    return np.column_stack(
        [*[flat(v[key][h:]) for key in names], np.repeat(calendar, assets, axis=0)]
    )


class Contrast:
    def __init__(self, fit, test, lpen=0.03, kind="full", objective="change"):
        x, u = scale(local(fit, kind), local(test, kind))
        self.shape = test["p"].shape
        n, d = x.shape
        A = np.column_stack([np.ones(n), x])
        P = A.T @ A
        P[1:, 1:] += n * lpen * np.eye(d)
        self.S = cho_factor(P, lower=True)
        self.L = A
        self.future = np.column_stack([np.ones(len(u)), u])
        self.n = n
        y = fit["y"].astype(float)
        target = np.log(y + 0.03)
        if objective == "change":
            level = np.maximum(0, np.exp(fit["market"][H:, :, 10].astype(float)) - 0.06)
            target -= np.log(level * np.sqrt(12) / GATE + 0.03)
        elif objective == "binary":
            target = 10 * (y > 1.0)
        elif objective != "level":
            raise KeyError(objective)
        y = target.ravel()
        b = cho_solve(self.S, self.L.T @ y)
        self.e = y - self.L @ b

    def calculate(self, m, s, penalty):
        x, z = scale(m, s)
        d = x.shape[1]
        # Residualize the common state by the available local forecast inputs.
        cross = self.L.T @ x
        proj = cho_solve(self.S, cross)
        mat = (x.T @ x) - (cross.T @ proj)
        v = x.T @ self.e
        for reg in penalty:
            coef = cho_solve(cho_factor(mat + (reg * self.n * d) * np.eye(d)), v)
            side = (self.future @ (proj @ coef)).reshape(self.shape)
            training = x @ coef
            now = z @ coef
            yield reg, training, now, side


def shift(p, d, rate=3.0):
    return expit(logit(np.asarray(p, float).clip(1e-6, 1 - 1e-6)) + np.clip(rate * d, -1.25, 1.25))


def compress(train, stream, bits=5):
    centers = lloyd(train, 1 << bits)
    ids = np.searchsorted(0.5 * (centers[:-1] + centers[1:]), stream).astype("u1")
    return ids, centers


def common(contrast, fit, send, key, mode, penalty, profile, stale=False):
    train = market_data(fit, key, mode, True, profile)
    stream = market_data(send, key, mode, False, profile)
    if stale:
        old = market_data(send, key, mode, False, profile, placement(send["t"]))
        stream = np.vstack([stream, old])
    return contrast.calculate(train, stream, penalty)
