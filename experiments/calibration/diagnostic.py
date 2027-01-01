"""Descriptive CORP decomposition for a binary forecast and within-hour rank checks."""

from __future__ import annotations

import numpy as np
from scipy.optimize import isotonic_regression


def order(p, y):
    """Sort once. Collapse exactly tied probabilities before every PAV fit."""
    mask = np.isfinite(y) & np.isfinite(p)
    row, col = np.where(mask)
    ix = np.argsort(p[row, col], kind="stable")
    r, c = row[ix], col[ix]
    x = p[r, c].astype(float)
    z = y[r, c].astype(float)
    first = np.r_[0, 1 + np.flatnonzero(x[1:] > x[:-1])]
    return x, z, r, first


def decompose(p, y):
    x, z, _, first = order(p, y)
    count = np.diff(np.r_[first, len(x)])
    positive = np.add.reduceat(z, first)
    fit = isotonic_regression(positive / count, weights=count)
    q = fit.x
    brier = np.mean((x - z) ** 2)
    rate = z.mean()
    uncertainty = rate * (1 - rate)
    potential = np.sum(count * q * (1 - q)) / len(x)
    # AUC counts a tied positive-negative pair as half right.
    negatives = count - positive
    auc = (positive * (np.cumsum(negatives) - 0.5 * negatives)).sum() / (
        negatives.sum() * positive.sum()
    )
    group = fit.blocks[:-1]
    frequency = np.add.reduceat(count, group)
    steps = np.stack((x[first[group]], q[group], frequency), axis=1)
    return dict(
        brier=brier,
        unc=uncertainty,
        mcb=brier - potential,
        dsc=uncertainty - potential,
        potential=potential,
        mean=x.mean(),
        observed=rate,
        auc=auc,
        steps=steps,
    )


def risk_brier(p, y, floor=0.2):
    """Integrate 2[c(1-y)1(p>=c)+(1-c)y1(p<c)] over c in [floor,1]."""
    # The positive-class error integrates to (1-max(p,floor))^2.
    z = np.maximum(p, floor)
    return np.where(y == 1, (1 - z) ** 2, z**2 - floor**2)


def ranking(p, y):
    """Concordance numerator and denominator across opposite labels in each hour."""
    win = np.zeros(len(y))
    size = np.zeros(len(y))
    for j in range(p.shape[1]):
        eligible = (y[:, j : j + 1] == 1) & (y == 0)
        diff = p[:, j : j + 1] - p
        size += np.sum(eligible, axis=1)
        win += np.sum((diff > 0) & eligible, axis=1) + 0.5 * np.sum(
            (diff == 0) & eligible, axis=1
        )
    return win, size


def risk_bands(score, y, reference=None):
    """For display only. Either score's own calibration, or common ex-ante bands."""
    bands = score if reference is None else reference
    data = []
    for lo, hi in [(0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.50), (0.50, 1.01)]:
        k = (bands >= lo) & (bands < hi) & np.isfinite(y)
        if not k.any():
            data.append(dict(n=0, lo=lo))
            continue
        q = score[k]
        a = y[k]
        data.append(
            dict(
                n=int(k.sum()),
                lo=lo,
                p=q.mean(),
                actual=int(a.sum()),
                rate=a.mean(),
                bias=q.mean() - a.mean(),
                brier=((q - a) ** 2).mean(),
            )
        )
    return data
