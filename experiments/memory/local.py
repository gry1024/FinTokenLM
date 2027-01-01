"""One-dimensional likelihood correction at each current state. All diagnostics causal."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from feedback import logits


def update(t, p, y, x, half=24, reset=False):
    """Return numerator and information for each query, split by same/other."""
    x = np.asarray(x)
    n, m = p.shape
    d = x.shape[-1]
    arrive = t + 3900
    end = np.searchsorted(arrive, t, side="right")
    last = t[0]
    start = 0
    state = np.zeros((m, d))
    info = np.zeros((m, d, d))
    result = np.zeros((n, m, 4))
    residual = np.nan_to_num(y - p)
    weight = np.nan_to_num(p * (1.0 - p))
    month = t.astype("datetime64[s]").astype("datetime64[M]").astype(int)
    for i, cut in enumerate(end):
        decay = np.exp2(-(t[i] - last) / (half * 3600.0))
        if reset and i > 0 and month[i] != month[i - 1]:
            state.fill(0.0)
            info.fill(0.0)
            start = i
        state *= decay
        info *= decay
        for j in range(start, cut):
            if reset and month[i] != month[j]:
                continue
            w = np.exp2(-(t[i] - arrive[j]) / (half * 3600.0))
            h = np.nan_to_num(x[j].astype(float), copy=False)
            state += w * residual[j, :, None] * h
            info += (w * weight[j, :, None] * h)[:, :, None] * h[:, None, :]
        q = x[i].astype(float)
        result[i, :, 0] = np.sum(q * state, axis=1)
        result[i, :, 1] = np.einsum("ij,ijk,ik->i", q, info, q)
        result[i, :, 2] = q @ state.sum(0) - result[i, :, 0]
        result[i, :, 3] = np.sum((q @ info.sum(0)) * q, axis=1) - result[i, :, 1]
        start = max(cut, start)
        last = t[i]
    return result


def local(p, stats, which="combined", prior=(8.0, 32.0), rate=1.0, limit=1.25):
    r, j, o, k = np.moveaxis(stats, -1, 0)
    here = r / (j + prior[0])
    there = o / (k + prior[1])
    offset = dict(own=here, other=there, combined=here + there, all=(r + o) / (j + k + prior[1]))
    return expit(logits(p) + (rate * offset[which]).clip(-limit, limit))
