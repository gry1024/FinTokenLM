"""A scalar per source with a direct meaning: fitted contribution to the others' log-RV."""

from __future__ import annotations
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from bridge import encode, aggregate, compress
from panel import H

COLS = (
    "activity",
    "notional",
    "size",
    "level",
    "signed return",
    "absolute return",
    "span",
    "path",
    "signed flow",
    "absolute flow",
    "count peak",
    "coverage",
    "flip",
    "updates",
    "jump",
    "minute ratio",
)
SETS = {
    "body": [4],
    "bodyflow": [4, 8],
    "flow": [8],
    "nondirectional": [j for j in range(16) if j not in (4, 8)],
    "level": [3],
    "turnover": [0, 1, 2, 10],
    "shape_x": [5, 6, 7, 9, 11, 12, 13, 14, 15],
}


def source(v, k, profile):
    if k in SETS:
        cols = np.ravel(np.asarray(SETS[k])[None, :] + 16 * np.arange(4)[:, None])
        return v["x"][:, :, cols]
    if "+" in k:
        return np.concatenate([source(v, a, profile) for a in k.split("+")], axis=-1)
    if k in ("direct", "direct5", "direct3", "direct1", "positive", "negative", "unsigned"):
        value = v["market"][..., [3, 8, 13]].astype(float).mean(2, keepdims=True)
        if k == "direct":
            return value
        if k == "positive":
            return value.clip(0.0)
        if k == "negative":
            return value.clip(max=0.0)
        if k == "unsigned":
            return np.abs(value)
        width = 1 << int(k[-1])
        return np.floor((value + 1.6) * width / 3.2).clip(0, width - 1)
    if k == "declining":
        return (v["plain"][..., -1:] < -1e-8).astype(float)
    if k == "same":
        return (v["market"][..., 12:13] < 0).astype(float)
    if k == "market_balanced":
        return v["market"]
    if k in ("plain", "candle"):
        return v[k]
    if k == "minute":
        return v["candle"][..., 4::16]
    if k in ("equal", "one_hour", "latest"):
        a = v["x"][..., 4::16]
        if k == "one_hour":
            return a[..., -1:]
        if k == "latest":
            return a[..., :1]
        return a.mean(2, keepdims=True)
    if k in ("fixed5", "fixed1", "fixed3", "fixed", "bar5", "abs4"):
        x = v["plain_candle" if k == "bar5" else "plain"].astype(float)
        if k == "abs4":
            return np.abs(x).mean(2, keepdims=True)
        a = x.mean(2, keepdims=True)
        if k == "fixed":
            return a
        width = 1 << int(k[-1])
        return np.floor((a + 1.6) * width / 3.2).clip(0, width - 1)
    if k == "sign":
        return v["market"][..., 2::5]
    if k == "sign1":
        return v["market"][..., 12:13]
    if k == "strength":
        return v["market"][..., 3::5]
    if k == "sign5":
        s = v["market"][..., 2::5]
        return np.where(s < 0.0, -1.0, 1.0)
    if k == "delta":
        u = profile[v["w"]].astype("f")
        w = np.zeros_like(u)
        w[1:] = u[1:] - u[:-1]
        return w
    if k == "sequence":
        u = profile[v["w"]].astype("f")
        a = np.zeros_like(u)
        a[1:] = u[1:] - u[:-1]
        c = np.zeros_like(u)
        c[6:] = u[6:] - sum(u[6 - i : -i] for i in range(1, 7)) / 6
        return np.concatenate([u, a, c], axis=-1)
    if k == "soft":
        z = v["z"].astype(float)
        distance = 0.5 * np.square(profile).sum(1) - (z @ profile.T)
        # Fixed spherical Gaussian, no test bandwidth estimate.
        p = np.exp(-(distance - distance.min(2, keepdims=True)) / 4.0)
        return p / p.sum(2, keepdims=True)
    if k == "xw":
        return np.concatenate([v["x"], np.eye(32, dtype="f")[v["w"]]], axis=2)
    return encode(v, k, profile)


def estimate(model, v, k, profile, reg=0.005):
    """Use a linear peer average to make a single source contribution exactly separable."""
    f = source(v, k, profile)[H:].astype(float)
    m = aggregate(f, True).reshape(model.n, -1)
    u = m.mean(0)
    sd = m.std(0).clip(0.015)
    m = (m - u) / sd
    lm = model.L.T @ m
    proj = cho_solve(model.S, lm)
    cols = m.shape[1]
    penalties = cols * np.ones(cols)
    if "+" in k:
        sizes = [source(v, a, profile).shape[-1] for a in k.split("+")]
        penalties = np.repeat(sizes, sizes)
    elif k == "market_balanced":
        penalties = np.full(cols, 5)
    mat = m.T @ m - (lm.T @ proj) + reg * model.n * np.diag(penalties)
    beta = cho_solve(cho_factor(mat), m.T @ model.e)
    local_beta = proj @ beta
    score_beta = beta / sd
    level = score_beta @ u
    predictions = f @ score_beta - level
    return dict(beta=score_beta, level=level, local=local_beta, scores=predictions)


def scores(v, k, profile, spec):
    return source(v, k, profile) @ spec["beta"] - spec["level"]


def calibrate(values, bits=5):
    """Sites share a dictionary; learning uses their own earlier scores only."""
    return compress(np.asarray(values).ravel(), np.empty(0), bits)[1]


def encode_scalar(x, c):
    return np.searchsorted((c[1:] + c[:-1]) * 0.5, x).astype("u1")


def transmitted(x, c):
    return c[encode_scalar(x, c)]


def exposure(model, spec):
    return (model.future @ spec["local"]).reshape(model.shape)


def broadcast(v, k, profile, spec, bits=5):
    s = scores(v, k, profile, spec)
    centers = calibrate(spec["scores"], bits)
    ids = encode_scalar(s, centers)
    message = centers[ids].mean(1)
    return message, ids, centers
