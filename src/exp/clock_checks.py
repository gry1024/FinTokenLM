"""Clock controls for residual_checks. The calibration clock comes from sin/cos UTC.

Call out.update(calendar_controls(engine,t,c,v,target,nassets,index,p0,direct,base))
immediately before the return of residual_checks._predict. No timestamps from
the prediction horizon are needed. All returned columns are event probabilities.
"""

from copy import copy
import numpy as np


def _phase(engine, x):
    names = engine.schema["names"]
    angle = np.arctan2(x[:, names.index("day")], x[:, names.index("night")])
    return np.rint(angle * 86400 / (2 * np.pi)).astype(int) % 86400


def _pool(a, b, index, prior):
    values = np.empty(len(b))
    for j in np.unique(b):
        mask = b == j
        sample = np.flatnonzero(a == j)
        past = np.searchsorted(sample, index[mask], side="left")
        values[mask] = (len(sample) - past + 25 * prior[mask]) / (len(sample) + 25)
    return values


def _joint(base, c, v, index, p0):
    # Add a fixed UTC basis to all 78 continuous columns. Re-use its exact
    # joint-update method so the next model adds only the proposed word.
    model = copy(base)
    center = c.mean(0)
    model.c = np.column_stack((base.c, c - center))
    model.v = np.column_stack((base.v, v - center))
    model.inv = np.linalg.inv(model.c.T @ model.c + 25 * np.eye(model.c.shape[1]))
    sums = np.empty((len(model.c) + 1, model.c.shape[1]), float)
    sums[-1] = 0.0
    np.cumsum(model.c[::-1], axis=0, dtype=float, out=sums[-2::-1])
    rhs = sums[index]
    rhs[:, 0] += 25 * p0
    model.w = rhs @ model.inv.T
    model.p = (model.v * model.w).sum(1)
    return model


def calendar_controls(engine, t, c, v, target, nassets, index, p0, direct, base):
    """Keep all context, location and scale estimates fixed across controls."""
    cal, val = _phase(engine, c), _phase(engine, v)
    h, k = [(u + 1800) // 3600 % 24 for u in (cal, val)]

    def blend(p):
        return (np.clip(p, 0, 1) + direct) / 2

    out = {
        "utc_floor": blend(_pool(cal // 3600, val // 3600, index, p0)),
        "utc_nearest": blend(_pool(h, k, index, p0)),
        "utc_20min": blend(_pool(cal // 1200, val // 1200, index, p0)),
    }
    basis = np.eye(24)
    full = _joint(base, basis[h], basis[k], index, p0)
    out["utc_continuous"] = blend(full.p)
    hard, soft = [], []
    for book in engine.books:
        a, m = engine.codes(c, book)
        b, w = engine.codes(v, book)
        one = np.eye(len(book[-1]))
        hard.append(full.add(one[a], one[b]))
        soft.append(full.add(m, w))
        del m, w
    out["utc_nested_hard"] = blend(np.mean(hard, axis=0))
    out["utc_nested_soft"] = blend(np.mean(soft, axis=0))
    return out
