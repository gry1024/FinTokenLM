"""Make the decoder and the hourly readout agree without changing a single word.

Project a pooled CDF onto the set of distributions supported by the actual
sample paths on the public scoring grid. All paths ending at one grid point
get equal mass. No label, hindsight resampling, or random fitting is needed.
"""

from __future__ import annotations
import numpy as np
from engine.market import GATE
from engine.codec import GRID, AT
from study.stats import scores


def projection(draws, direct):
    """Return the CRPS projection of the direct hour head and equal weights.

    draws is a one-hour realized volatility ratio in gate units, [rows,draws].
    direct is a survival function on GRID, [rows,132]. The projection is
    linear on this subspace, so 1/2 times each solution gives the projection
    of their equal-weight average.
    """
    n, k = draws.shape
    m = len(GRID)
    loc = np.searchsorted(GRID, draws, side="left").clip(max=m - 1)
    ix = np.arange(n)[:, None]
    count = np.bincount((ix * m + loc).ravel(), minlength=n * m).reshape(n, m)
    used = count > 0
    levels = np.arange(m)[None, :]
    left = np.maximum.accumulate(np.where(used, levels, -1), axis=1)
    right = np.minimum.accumulate(np.where(used, levels, m)[:, ::-1], axis=1)[:, ::-1]
    right = np.column_stack([right[:, 1:], np.full(n, m)])
    a = np.minimum(left.clip(0), m - 1)
    b = right.clip(max=m - 1)
    area = np.column_stack([np.zeros(n), np.cumsum(direct[:, :-1] * np.diff(GRID), axis=1)])
    length = GRID[b] - GRID[a]
    height = (area[ix, b] - area[ix, a]) / np.where(length > 0, length, 1.0)
    projected = np.where(left < 0, 1.0, np.where(right == m, 0.0, height))
    mass = np.diff(-projected, axis=1, prepend=-1.0)
    weight = mass[ix, loc] / count[ix, loc]
    initial = 1.0 - np.cumsum(count, axis=1) / k
    return initial, projected, weight


def assign(samples, direct):
    """Weights for the exact sequence in each branch, no paths discarded."""
    initial, projected, weight = projection(samples[:, :, 0] / GATE, direct)
    k = weight.shape[1]
    return (initial + projected) / 2, (weight + 1.0 / k) / 2


def assess(samples, direct, truth):
    x = samples[:, :, 0] / GATE
    a, d, w = projection(x, direct)
    k = w.shape[1]
    h = 0.5 * (w + 1 / k)
    scores_q = (a + d) * 0.5
    up = samples[:, :, 1] > 1e-5
    curves = {"ar": a, "guided": scores_q, "direct": direct, "blend": 0.5 * (a + direct), "projected": d}
    out = dict(
        ess=1.0 / (h * h).sum(axis=1),
        single=h.max(1),
        no_event=a[:, AT] == 0,
        no_normal=a[:, AT] == 1,
        half_moved=0.5 * np.sum(np.abs(h - 1 / k), axis=1),
        above_max=truth[:, 0] / GATE > x.max(1),
        ar_up=up.mean(axis=1),
        guided_up=(h * up).sum(axis=1),
        ar_direction=(up.mean(axis=1) - (truth[:, 1] > 1e-5)) ** 2,
        guided_direction=((h * up).sum(axis=1) - (truth[:, 1] > 1e-5)) ** 2,
    )
    for name, law in curves.items():
        metrics = scores(law, truth[:, 0].astype("d") / GATE)
        metrics["p"] = law[:, AT]
        out.update({name + "_" + k: z for k, z in metrics.items()})
    return out
