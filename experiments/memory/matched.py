"""Test exchangeability of donor identities given every past hour's W exposure.

These controls inherit the number of matching donors per time. They are
mechanism probes, not deployable no-word alternatives.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from feedback import logits


def matched(t, p, y, code, half=24.0, prior=32.0, horizon=240):
    arrivals = t + 3900
    n, m = p.shape
    valid = np.isfinite(y) & np.isfinite(p)
    error = np.where(valid, y - p, 0.0)
    info = np.where(valid, p * (1.0 - p), 0.0)
    names = ("exact", "nearP", "mix")
    result = {k: np.zeros_like(p, dtype=float) for k in names}
    self_mask = ~np.eye(m, dtype=bool)
    mass = np.zeros_like(p, dtype=float)
    distinct = np.zeros_like(mass)
    nobs = np.zeros_like(mass)
    for i, now in enumerate(t):
        lo, hi = np.searchsorted(arrivals, [now - 3600 * horizon, now + 1])
        if lo >= hi:
            continue
        sl = slice(lo, hi)
        w = np.exp2(-(now - arrivals[sl]) / (3600.0 * half))
        usable = self_mask[None, :, :] & valid[sl, None, :]
        exact = (code[i][None, :, None] == code[sl, None, :]) & usable
        size = exact.sum(-1)
        # Pick the same number of donor markets at the very same lag,
        # selecting by distance between original calibrated probabilities.
        dist = np.abs(p[sl, None, :] - p[i][None, :, None])
        order = np.argsort(np.where(usable, dist, np.inf), axis=-1, kind="stable")
        near = np.empty_like(exact)
        np.put_along_axis(near, order, np.arange(m) < size[..., None], axis=-1)
        mix = usable * (size / usable.sum(-1).clip(1))[..., None]
        assert np.array_equal(near.sum(-1), size)
        mass[i] = w @ size
        distinct[i] = exact.any(0).sum(1)
        nobs[i] = size.sum(0)
        for k, condition in zip(names, (exact, near, mix)):
            s = np.einsum("l,lij,lj->i", w, condition, error[sl])
            f = np.einsum("l,lij,lj->i", w, condition, info[sl])
            result[k][i] = s / (prior + f)
    pred = {k: expit(logits(p) + offset.clip(-1.25, 1.25)) for k, offset in result.items()}
    return pred, dict(mass=mass, distinct=distinct, nobs=nobs)
