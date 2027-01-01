"""One frozen Z -> 5 bits, with two readouts. No market identifier or R at encoding."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from dispatch.coding import continuous, lloyd, lookup, project
from engine.market import GATE

CODES = ("W", "Shape", "D5", "Z5", "A5", "Grid", "J23", "J32")
ALL = ("none", *CODES, "Z")
KNOTS = (0.45, 0.65, 0.85, 1.0, 1.3, 1.6, 2.2, 3.0)
STEPS = np.diff(np.log(KNOTS))
TRAPEZOID = 0.5 * (np.r_[0.0, STEPS] + np.r_[STEPS, 0.0])
ALLOC = {"J32": (8, 4), "J23": (4, 8)}


def nearest(c, x):
    return np.searchsorted((c[:-1] + c[1:]) * 0.5, x).astype("u1")


def fixed(x):
    return np.floor((x + 1.6) * 10).clip(0, 31).astype("u1")


def amplitude_indices(lex):
    return [lex["fields"].tolist().index("amplitude12>" + str(k)) for k in KNOTS]


def teacher(curve, level):
    return project(curve, np.zeros(len(curve)), level, GATE)[:, 0]


def axes(z, s):
    # Z is in the standardized coordinates of the original W vocabulary.
    p = z[:, s["amp"]] / s["factor"] + s["center"]
    return p @ TRAPEZOID, z @ s["beta"] + s["bias"]


def learn(z, d, lex):
    """Use only the vocabulary month. d is known from the same already closed history."""
    n = len(d)
    x = z.astype(float)
    mu = x.mean(0)
    sd = x.std(0).clip(0.015)
    x = (x - mu) / sd
    beta = np.linalg.solve(x.T @ x + 1.0e-3 * n * np.eye(x.shape[1]), x.T @ (d - d.mean())) / sd
    cols = amplitude_indices(lex)
    s = dict(
        amp=np.asarray(cols),
        factor=lex["factor"][cols],
        center=lex["center"][cols],
        beta=beta,
        bias=d.mean() - mu @ beta,
    )
    a, b = axes(z, s)
    s["a32"] = lloyd(a, 32)
    s["grid"] = np.quantile(np.column_stack([a, b]), [0.01, 0.99], axis=0)
    for key, (nr, nd) in ALLOC.items():
        c = s[key + "_risk"] = lloyd(a, nr)
        slot = nearest(c, a)
        s[key + "_dir"] = np.stack([lloyd(b[slot == i], nd) for i in range(nr)])
    return s


def encode(z, s, key="J32"):
    """Pure production interface. Z has shape [n, 66]."""
    a, b = axes(z, s)
    return quantize(a, b, s, key)


def quantize(a, b, s, key):
    nr, nd = ALLOC[key]
    r = nearest(s[key + "_risk"], a)
    c = s[key + "_dir"][r]
    j = (b[:, None] > (c[:, :-1] + c[:, 1:]) * 0.5).sum(1)
    return (r * nd + j).astype("u1")


def controls(d, s):
    z = d["z"]
    a, b = axes(z, s)
    low, high = s["grid"]
    g = (
        np.floor((np.column_stack([a, b]) - low) / (high - low) * [8, 4])
        .clip(0, [7, 3])
        .astype("u1")
    )
    codes = dict(
        W=d["w"],
        Shape=d["shape"],
        D5=fixed(d["d"]),
        Z5=fixed(b),
        A5=nearest(s["a32"], a),
        Grid=g[:, 0] * 4 + g[:, 1],
    )
    for key in ALLOC:
        codes[key] = quantize(a, b, s, key)
    return codes, b


def bank(idx, y):
    n = np.bincount(idx, minlength=32)
    sums = np.bincount(idx, weights=y, minlength=32)
    return np.divide(sums, n, out=np.full(32, y.mean()), where=n > 0)


def readers(v, s):
    # Physical displacement is used as a contemporaneous training target, not as an extra feature.
    level = v["level"].astype(int)
    s["log_r"] = bank(level, v["r"])
    for name, ids in controls(v, s)[0].items():
        s["prototype_" + name] = lookup(level, ids, v["p"], 0.0)[0]
        s["observed_" + name] = bank(ids, v["d"])
        s["direction_" + name] = fixed(s["observed_" + name])
        s["count_" + name] = np.bincount(ids, minlength=32)
    s["direction_D5"] = np.arange(32, dtype="u1")


def decode_z(z, level, s):
    p = z[:, s["amp"]] / s["factor"] + s["center"]
    return teacher(p, s["log_r"][level])


def calibration_payload(d, s):
    level = d["level"]
    return dict(level=level, **controls(d, s)[0], Z=decode_z(d["z"], level, s))


def apply(coef, level, p):
    return expit(coef[level] + coef[-1] * logit(p.clip(1e-6, 1 - 1e-6)))


def calibrate(d, s):
    r, y = d["level"].astype(int), d["event"].astype(float)
    s["base"] = lookup(r, np.zeros_like(r), y)[0][:, 0]
    grid = np.broadcast_to(np.arange(32)[:, None], (32, 32))
    for k in CODES:
        ids = d[k]
        freq, n = lookup(r, ids, y, 0.0)
        p = s["prototype_" + k]
        coef = continuous(grid, p, freq, n)
        s["local_" + k] = apply(coef, grid, p)
        s["table_" + k] = lookup(r, ids, y)[0]
    s["continuous"] = continuous(r, d["Z"], y)


def predictions(level, ids, pz, s):
    q = {"none": s["base"][level]}
    for name, b in ids.items():
        q[name] = s["local_" + name][level, b]
        q["table_" + name] = s["table_" + name][level, b]
    q["Z"] = apply(s["continuous"], level, pz)
    return q
