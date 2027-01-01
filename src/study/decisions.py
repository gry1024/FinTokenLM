"""Alert decisions, position sizing, and a self-financing spot simulation.

This operates on already issued forecasts. Cost is charged on both purchases
and sales, including inventory drift, delayed entry and liquidation at a data gap.
Returns must be natural log returns in basis points during the scored hour.
"""

from __future__ import annotations
import numpy as np
from engine.codec import GRID
from engine.risk_budget import moments, from_moments


def sizes(curves):
    mu, m2 = moments(GRID, curves)
    return from_moments(mu, m2, 1.0)["position"]


def decisions(t, prob, y, threshold=0.2):
    on = prob >= threshold
    real = y > 1.0
    link = np.r_[False, np.diff(t) == 3600][:, None]
    fresh = link & on & ~np.roll(on, 1, axis=0)
    onset = link & real & ~np.roll(real, 1, axis=0)
    return dict(
        active=on.sum(1),
        missed=(~on & real).sum(1),
        false=(on & ~real).sum(1),
        fresh=fresh.sum(1),
        fresh_true=(fresh & real).sum(1),
        fresh_false=(fresh & ~real).sum(1),
        starts=onset.sum(1),
        starts_on=(onset & on).sum(1),
        starts_fresh=(onset & fresh).sum(1),
        expected=prob.sum(1),
        count=real.sum(1),
        count_mae=np.abs(prob.sum(1) - real.sum(1)),
        count_mse=(prob.sum(1) - real.sum(1)) ** 2,
    )


def simulate(t, position, returns_bp, fee_bp):
    # Weights are post-cost fractions of total wealth. Prior drift depends only
    # on the previous target and return when positions are fully reset hourly.
    weights = np.asarray(position, dtype=float) / position.shape[1]
    move = np.expm1(np.asarray(returns_bp, dtype=float) / 1.0e4)
    cost = float(fee_bp) / 1.0e4
    g = 1 + (move * weights).sum(1)
    after = weights * (move + 1) / g[:, None]
    linked = np.diff(t) == 3600
    old = np.vstack((np.zeros((1, after.shape[1])), after[:-1] * linked[:, None]))
    fee = np.zeros_like(g)
    for _ in range(7):
        traded = np.sum(np.abs((1.0 - fee[:, None]) * weights - old), axis=1)
        fee = cost * traded
    # Exit if the next forecast does not begin where this holding period ends.
    closing = after.sum(1) * np.r_[~linked, True]
    factor = (1 - fee) * g * (1 - cost * closing)
    nav = np.cumprod(factor)
    dd = 1 - nav / np.maximum.accumulate(np.maximum(1.0, nav))
    turn = traded + (1.0 - fee) * g * closing
    return dict(
        nav=nav,
        turnover=turn,
        drawdown=dd,
        gross=g - 1,
        net=factor - 1,
        cost=turn * cost,
        position=weights.sum(1),
    )


def risk(position, y):
    gap = position * y - 1
    return dict(
        weight=float(position.mean()),
        over=int((gap > 0).sum()),
        excess=float((np.maximum(gap, 0.0) ** 2).mean()),
        under=float((np.minimum(gap, 0.0) ** 2).mean()),
        track=float((gap**2).mean()),
    )


def strategy(t, position, returns_bp, y):
    gross = risk(position, y)
    gross["n"] = y.size
    gross["charges"] = {}
    for cost in [0, 2, 5, 10]:
        a = simulate(t, position, returns_bp, cost)
        gross["charges"][str(cost)] = dict(
            growth=a["nav"][-1] - 1,
            max_drawdown=a["drawdown"].max(),
            turnover=a["turnover"].sum(),
            hours=len(t),
            hourly_sd=a["net"].std(ddof=1),
        )
    return gross
