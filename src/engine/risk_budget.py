"""Single-asset spot sleeve with a preannounced hourly volatility budget.

All public functions accept NumPy arrays or scalars. The asset axis, if any,
is last before the survival-curve axis. No training or information across rows.
The operating goal is squared *tracking* error, including under-deployment.
These numbers are risk diagnostics, never cash P&L or a fee calculation.
"""
from __future__ import annotations

import numpy as np


def moments(grid, survival):
    """E[Y], E[Y²] for Y = hourly RV / gate, using a common discrete support.

    Column j is P(Y > grid[j]). The last column must be zero. The final grid
    point receives residual forecast mass. Outcomes are never clipped here.
    """
    g, s = np.asarray(grid, float), np.asarray(survival)
    if g.ndim != 1 or len(g) < 2 or g[0] != 0 or not np.all(np.diff(g) > 0):
        raise ValueError("grid must increase from zero")
    if s.ndim == 0 or s.shape[-1] != len(g) or not np.isfinite(s).all():
        raise ValueError("expected finite survival curves on the supplied grid")
    if (s[..., -1] != 0).any() or (s < 0).any() or (s > 1).any():
        raise ValueError("require probabilities in [0,1] ending at zero")
    if np.any(s[..., 1:] > s[..., :-1] + 2e-6):
        raise ValueError("survival curves must be nonincreasing")
    weights = np.column_stack((np.diff(g), np.diff(g*g)))
    m = (s[..., :-1].reshape(-1, len(g)-1) @ weights).reshape(s.shape[:-1]+(2,))
    return m[..., 0], m[..., 1]


def from_moments(mean, second, gate_bp, target_bp=None):
    """Choose a position before observing the future. Input moments are in gate units."""
    if target_bp is None:
        target_bp = gate_bp
    mu, m2, gate, budget = np.broadcast_arrays(
        *map(lambda x: np.asarray(x, float), (mean, second, gate_bp, target_bp)))
    if any(not np.isfinite(x).all() for x in (mu, m2, gate, budget)):
        raise ValueError("finite values required")
    if (gate <= 0).any() or (budget <= 0).any() or (mu < 0).any() or (m2 < 0).any():
        raise ValueError("positive gate and budget, nonnegative moments required")
    if np.any(m2 + 2e-6*np.maximum(1.,m2) < mu*mu):
        raise ValueError("second moment cannot be smaller than squared mean")
    # argmin E[(a Y / h - 1)^2], h = target / gate, 0 <= a <= 1.
    # If risk is forecast to be identically zero, all a tie. Keep full exposure.
    a = np.divide((budget/gate)*mu, m2, out=np.ones_like(m2), where=m2 > 0)
    a = np.clip(a, 0., 1.)
    return dict(gate_bp=gate, target_bp=budget, forecast_mean_bp=mu*gate,
                forecast_rms_bp=np.sqrt(m2)*gate, position=a, cash=1.-a)


def plan(grid, survival, gate_bp, target_bp=None):
    """Freeze this output at forecast time. No realized outcomes accepted."""
    return from_moments(*moments(grid, survival), gate_bp, target_bp)


def settle(order, realized_ratio):
    """Attach untrimmed realized RV / gate when the observation has fully matured."""
    y = np.asarray(realized_ratio, float)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("realized RV / gate must be finite and nonnegative")
    # Refuse accidental outer products, e.g. (N,1) labels with (N,) decisions.
    y = np.broadcast_to(y, np.shape(order["position"]))
    realized = y * order["gate_bp"]
    used = order["position"] * realized
    ratio = order["position"] * y * (order["gate_bp"] / order["target_bp"])
    gap = ratio - 1.
    return dict(**order, realized_bp=realized, deployed_bp=used,
                actual_ratio=ratio, gap_bp=used-order["target_bp"], over=gap>0,
                track=gap**2, excess=np.maximum(gap,0.)**2,
                short=np.minimum(gap,0.)**2)


def evaluate(grid, survival, realized_ratio, gate_bp, target_bp=None):
    """Convenience for a completed fold. Pass realized RV / gate, not raw bp."""
    return settle(plan(grid, survival, gate_bp, target_bp), realized_ratio)


def summary(rows):
    """Aggregate one completed fold without averaging prior per-fold averages."""
    return dict(n=int(np.size(rows["track"])), position=float(np.mean(rows["position"])),
                track=float(np.mean(rows["track"])), excess=float(np.mean(rows["excess"])),
                short=float(np.mean(rows["short"])), over=int(np.sum(rows["over"])))


def paired(rows, reference):
    """Compare two already-aligned forecasts of the same outcomes and budgets."""
    for field in ("target_bp", "realized_bp"):
        np.testing.assert_allclose(rows[field], reference[field], rtol=1e-10, atol=1e-10)
    a, b = np.asarray(rows["over"]), np.asarray(reference["over"])
    if a.shape != b.shape:
        raise ValueError("unequal panels")
    return dict(delta_track=np.asarray(rows["track"])-np.asarray(reference["track"]),
                prevented=int((~a & b).sum()), new=int((a & ~b).sum()),
                delta_position=np.asarray(rows["position"])-np.asarray(reference["position"]))
