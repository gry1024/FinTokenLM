"""Duration of follow-up after a volatility alarm.

Time 0 is the close of the last fully observed five-minute market state.
For the score at time j in 2..13, the history contributes exactly the last
max(12-j,0) known blocks. The first generated step affects earlier rolling
scores but is dropped at time 13. A current jump is never forecast again.
"""

from __future__ import annotations
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import BASE, GATE
from development.source import historical

POINTS = np.arange(1, 13)
RATES = (0.5, 0.8, 0.9)
CANDIDATES = ("silence", "all", "repeat", "six_hour", "prior", "table")


def frame(raw, idx):
    b, t, u = raw
    z = b[:, 11] / (u[0] * GATE)
    idx = np.asarray(idx)
    memory = z[idx[:, None] + np.arange(-71, 1)]
    path = z[idx[:, None] + np.arange(1, 14)]
    return memory[:, -12:], np.sqrt(np.mean(memory**2, axis=1)), path


def floor(history):
    """Known variance remaining at t+10,...,t+65, in squared threshold units."""
    back = np.cumsum(history[:, ::-1] ** 2, axis=1, dtype=float)[:, ::-1]
    return np.column_stack((back[:, 2:], np.zeros((len(history), 2))))


def high_marks(known, steps):
    """Return 12 actual or generated flags and the last active checkpoint."""
    var = steps.astype(float) ** 2
    new = np.cumsum(var, axis=-1)[..., 1:]
    new[..., -1] -= var[..., 0]
    high = new + (known[:, None, :] if new.ndim == 3 else known) > 1.0
    return high, np.max(high * POINTS, axis=-1)


def survival(last):
    return (last[..., None] >= POINTS).astype(float)


def frequencies(last, weights=None):
    n, k = last.shape
    counts = np.bincount(
        (last + np.arange(n)[:, None] * 13).ravel(),
        weights=None if weights is None else weights.ravel(),
        minlength=n * 13,
    ).reshape(n, 13)
    if weights is None:
        counts = counts.astype(float) / k
    return np.cumsum(counts[:, ::-1], axis=-1)[:, ::-1][:, 1:].clip(0, 1)


def features(history, scale):
    lower = np.max((floor(history) > 1.0) * POINTS, axis=-1)
    level = np.searchsorted([1.1, 1.3, 1.6, 2.2, 3.0], np.linalg.norm(history, axis=-1))
    slow = np.searchsorted([0.6, 0.9, 1.2, 1.8], scale * np.sqrt(12))
    return lower, (lower * 6 + level) * 5 + slow


def fit(group, m):
    """Fixed 11 x 6 x 5 gridded distribution with shrinkage to floor-level groups."""
    rows = []
    for s in BASE:
        raw, ix = historical(group, m, s, "reader")
        h, b, y = frame(raw, ix)
        ok = np.linalg.norm(h, axis=-1) > 1.0
        lower, label = features(h[ok], b[ok])
        truth = high_marks(floor(h[ok]), y[ok])[1]
        rows.append(np.column_stack((lower, label, truth)))
    refs = np.concatenate(rows)
    c = survival(refs[:, 2])
    prior = np.mean(c, axis=0)

    def fit_cells(key, n, prior, pseudo):
        den = np.bincount(key, minlength=n)
        hits = np.zeros((n, 12))
        np.add.at(hits, key, c)
        return (hits + pseudo * prior) / (den[:, None] + pseudo)

    back = fit_cells(refs[:, 0], 11, prior, 128)
    table = fit_cells(refs[:, 1], 330, np.repeat(back, 30, axis=0), 64)
    return prior, table, len(refs)


def baselines(prior, table, h, b):
    lower, idx = features(h, b)
    known = floor(h)
    first = survival(lower)
    assert np.all(first[:, -1] == 0)
    constant = np.broadcast_to(b[:, None], (len(h), 13))
    old = np.column_stack((h, h[:, 0]))
    return dict(
        silence=first,
        all=np.ones_like(first),
        repeat=survival(high_marks(known, old)[1]),
        six_hour=survival(high_marks(known, constant)[1]),
        prior=np.maximum(first, prior),
        table=np.maximum(first, table[idx]),
    )


def scores(curve, d, lower):
    terms = np.square(curve - survival(d))
    n = 12 - lower
    result = dict(
        rps=terms.mean(-1),
        free_loss=terms.sum(-1),
        free_n=n,
        horizon=curve[:, -1],
        end_brier=terms[:, -1],
        mean_minutes=5 * curve.sum(1),
    )
    for q in RATES:
        suffix = str(round(q * 100))
        plan = np.sum(curve > 1 - q + 1.0e-10, axis=-1)
        early = np.maximum(0, d - plan) * 5
        late = np.maximum(0, plan - d) * 5
        result.update(
            {
                "stay" + suffix: plan * 5,
                "short" + suffix: early,
                "excess" + suffix: late,
                "late_alarm" + suffix: (early > 0).astype(float),
                "cost" + suffix: late + round(q / (1 - q)) * early,
            }
        )
    return result
