"""Daily calibration with settlement lag, common across all active symbols.

Only the local calibration bank and its previous issued probabilities are
needed. fit_day takes already matured labels. replay uses documented stamps
rather than row counts. Neither routine fits an outcome from the issue day.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

DAY = 86400
LAG = 3900
HALF = 14
PRIOR = np.array([8.0, 128.0])
ASSET_PRIOR = 32.0
PIVOT = logit(0.2)


def logits(x):
    return logit(np.clip(x, 1.0e-6, 1.0 - 1.0e-6)).astype(float)


def fit_day(p, y, age, half=HALF):
    """Return common intercept/slope adjustment plus optional shrunk offsets."""
    valid = np.isfinite(p) & np.isfinite(y)
    target = np.where(valid, y, 0.0)
    x = logits(np.where(valid, p, 0.2).astype(float))
    h = x - PIVOT
    # One simultaneous cross-section contributes one observation of weight.
    weight = valid * np.exp2(-age[:, None] / (half * DAY))
    w = weight / valid.sum(1, keepdims=True).clip(1)
    coeff = np.zeros(2)
    for _ in range(12):
        q = expit(x + coeff[0] + coeff[1] * h)
        e = w * (q - target)
        g = w * q * (1.0 - q)
        v = (g * h).sum()
        mat = np.array([[g.sum() + PRIOR[0], v], [v, (g * h * h).sum() + PRIOR[1]]])
        delta = np.linalg.solve(mat, np.array([e.sum(), (e * h).sum()]) + PRIOR * coeff)
        coeff -= delta / max(1.0, abs(delta[0]) / 0.8, abs(delta[1]) / 0.2)
        if coeff[1] < -0.9:
            coeff[1] = -0.9
        if np.max(abs(delta)) < 1.0e-8:
            break
    corrected = x + coeff[0] + coeff[1] * h
    # Stage two fits each asset separately, shrinking offsets toward the shared map.
    extra = np.zeros(x.shape[1])
    for _ in range(10):
        q = expit(corrected + extra)
        change = ((weight * (q - target)).sum(0) + ASSET_PRIOR * extra) / (
            (weight * q * (1.0 - q)).sum(0) + ASSET_PRIOR
        )
        extra -= change.clip(-0.8, 0.8)
        if np.max(abs(change)) < 1.0e-8:
            break
    return coeff, extra


def apply(p, coeff, extra=0.0):
    x = logits(np.asarray(p, dtype=float))
    return expit(x + coeff[0] + coeff[1] * (x - PIVOT) + extra)


def replay(t, p, y, half=HALF):
    """Run one calendar independently from zero history; retain all predictions."""
    t = np.asarray(t, np.int64)
    p = np.asarray(p, float)
    if not np.all(t[1:] > t[:-1]):
        raise ValueError("Need strictly increasing times")
    settled = t + LAG
    dates = np.unique(t // DAY) * DAY
    pooled = p.copy()
    local = p.copy()
    history = []
    for day in dates:
        a, b = np.searchsorted(t, [day, day + DAY])
        lo = np.searchsorted(settled, day - 4 * half * DAY)
        hi = np.searchsorted(settled, day, side="right")
        if not np.any(np.isfinite(y[lo:hi])):
            continue
        assert hi <= a and settled[hi - 1] <= day
        coef, extra = fit_day(p[lo:hi], y[lo:hi], day - settled[lo:hi], half)
        pooled[a:b] = apply(p[a:b], coef)
        local[a:b] = apply(p[a:b], coef, extra)
        history.append([day, settled[hi - 1], int(np.isfinite(y[lo:hi]).sum()), *coef])
    return pooled, local, np.asarray(history)
