"""Daily monotone recalibration of residual alarm duration. Requires only NumPy."""

from __future__ import annotations
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
from proof.read import load
from recovery.read import observations

J = np.arange(1, 13)
KEY = ("a", "b", "c", "e")
IDENTITY = np.array([0., 1., 0., 0.])
RIDGE = 4. * 12   # multiply the specified objective by twelve
PANELS = ("client", "cohort", "early", "transfer")
PATHS = ("gru_word", "gru_base", "gru_raw", "gru_raw_word", "gru_candle", "gru_shape", "gru_soft",
         "v1_word", "v1_base", "table", "six_hour", "repeat")
DIRECT = ("word", "base", "raw", "raw_word", "candle", "shape", "ratio")


def dataset(group):
    records = observations(group)
    meta, panel = load(group)
    if meta["assets"] != records["assets"].tolist():
        raise ValueError("market roster")
    # The two archives order their rows differently. Rejoin by origin AND asset.
    shift = lambda r: r["t"].astype("i8") * 256 + r["asset"]
    perm = np.argsort(shift(records))
    idx = np.flatnonzero(panel["previous"] > 1.)
    if not np.array_equal(shift(records)[perm], shift(panel)[idx]):
        raise ValueError("mismatched alarm origins")
    z = {k: records[k][perm].astype("i8") for k in ("t", "asset", "d", "lower")}
    z.update(assets=records["assets"], previous=panel["previous"][idx].astype(float))
    z["original"] = np.argsort(perm)
    z["months"] = meta["months"]
    curves = {}
    for key in PATHS:
        v = records[key][perm]
        curves[key] = v.astype(float) / 384 if v.dtype.kind == "u" else v
    for arm in DIRECT:
        curves["direct_" + arm] = panel["p__" + arm][idx, None].astype(float)
    for arm in ("word", "raw"):
        curves["last_" + arm] = curves["gru_" + arm][:, -1:]
    # Predict from the floor and checkpoint alone, or also log(previous volatility / gate).
    curves["floor_clock"] = np.full((len(idx), 1), .5)
    curves["level"] = (z["previous"] / (1 + z["previous"]))[:, None]
    known = J <= z["lower"][:, None]
    return z, {k: np.where(known, 1., p) for k, p in curves.items()}


def quadratic(h, rhs):
    """Joint Newton solution with nonnegative slopes for logit and time remaining."""
    candidate = np.linalg.solve(h, rhs)
    if candidate[1] >= 0 and candidate[2] >= 0:
        return candidate
    # Test each boundary face, then their intersection.
    values = []
    for keep in ([0, 1, 3], [0, 2, 3], [0, 3]):
        v = np.zeros(4)
        v[keep] = np.linalg.solve(h[np.ix_(keep, keep)], rhs[keep])
        if min(v[1], v[2]) >= 0:
            values.append(v)
    return max(values, key=lambda v: v @ rhs)


def fit(history, total_y, theta):
    """Penalized pooled logistic fit with the previous day's optimum as start."""
    for _ in range(100):
        fitted = 1 / (1 + np.exp(-(history @ theta)))
        w = fitted * (1 - fitted)
        gradient = history.T @ fitted - total_y + RIDGE * (theta - IDENTITY)
        h = history.T @ (history * w[:, None]) + RIDGE * np.eye(4)
        delta = quadratic(h, h @ theta - gradient) - theta
        # A bounded change in every logit keeps the damped step descending.
        bound = abs(delta) @ np.array([1., 6.65, 1., 1.])
        if bound <= 1e-7:
            return theta + delta
        theta = theta + min(1., 1.2 / bound) * delta
    raise ArithmeticError("no convergence")


def recalibrate(t, lower, d, survival):
    """Forecast today's alarms using only rows that settled by UTC midnight."""
    if np.any(np.diff(t) < 0):
        raise ValueError("sort by UTC origin first")
    free = J > lower[:, None]
    off = np.r_[0, np.cumsum(free.sum(1))]
    p = np.clip(survival, 1 / 768, 767 / 768)
    x = np.stack((np.ones_like(p), np.log(p / (1-p)),
                  (12-J)/(12-lower[:, None]), np.broadcast_to(lower[:, None]/12, p.shape)), -1)
    x = np.ascontiguousarray(x[free])
    prob = np.ones_like(p)
    days, starts = np.unique(t//86400, return_index=True)
    ends = np.r_[starts[1:], len(t)]
    log = np.empty((len(days), 5))
    total_y = np.zeros(4)
    theta = IDENTITY.copy()
    old = 0
    for i, (day, start, end) in enumerate(zip(days, starts, ends)):
        stop = np.searchsorted(t, day*86400 - 3900, side="right")
        if stop > old:
            actual = (J <= d[old:stop, None])[free[old:stop]]
            total_y += x[off[old]:off[stop]].T @ actual
            theta = fit(x[:off[stop]], total_y, theta)
            old = stop
        vals = x[off[start]:off[end]] @ theta
        prob[start:end][free[start:end]] = 1 / (1 + np.exp(-vals))
        log[i, 0], log[i, 1:] = stop, theta
    return prob, dict(days=days, index=np.repeat(np.arange(len(days)), ends-starts), daily=log)


def plan(lower, d, p):
    """Single irreversible decision at t, coverage begins at t+5 minutes."""
    y = J <= d[:, None]
    stay = (p > 0.2 + 1.e-10).sum(1)
    short, extra = 5*np.maximum(d-stay, 0), 5*np.maximum(stay-d, 0)
    skipped = J > stay[:, None]
    count = int(skipped.sum())
    released = 5*(12-stay)
    cost = extra + 4*short
    missed = short > 0
    mean = lambda values: float(np.mean(values))
    return dict(stay=stay, cost=cost, short=short, extra=extra,
                summary=dict(plan=mean(stay)*5, short=mean(short), extra=mean(extra), cost=mean(cost),
                             min_saved=mean(released - 5*short), rps=mean((p-y)**2),
                             released=mean(released), shortened=int((stay<12).sum()),
                             early=int(missed.sum()), early_15=int((short >= 15).sum()),
                             predicted_skip_risk=mean(p[skipped]) if count else None,
                             actual_skip_risk=mean(y[skipped]) if count else None))
