"""Causal error memory at settled hourly issues. The same stream drives each key."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit


def logits(p):
    return logit(np.clip(p.astype(float), 1.0e-6, 1.0 - 1.0e-6))


def adjust(clock, p, target, f, half=14 * 24, prior=32.0, cap=1.25, lag=3900, date_only=False):
    """A ridge fit of the score residual in the tangent space of p.

    Store the discounted negative score and Fisher information computed at
    each previously issued p. Apply the Newton step as an additive log odds
    shift, clipped at cap. Feedback enters only after its availability time.
    """
    t = np.asarray(clock, dtype="i8")
    arrival = t + lag
    update = t // 86400 * 86400 if date_only else t
    mature = np.searchsorted(arrival, update, side="right")
    n, a = p.shape
    f = np.asarray(f)
    dim = f.shape[-1]
    assert f.shape[:2] == (n, a)
    loss = np.nan_to_num(target - p)
    var = np.nan_to_num(p * (1 - p))
    stat = np.zeros(dim)
    fisher = np.zeros((dim, dim))
    penalty = np.diag(np.broadcast_to(prior, dim).copy())
    delta = np.zeros_like(p, dtype=float)
    last = t[0]
    start = 0
    for i in range(n):
        if update[i] != last or mature[i] != start:
            decay = np.exp2(-(update[i] - last) / (3600 * half))
            stat *= decay
            fisher *= decay
            for j in range(start, mature[i]):
                weight = np.exp2(-(update[i] - arrival[j]) / (3600 * half))
                past = f[j].astype(float)
                stat += weight * (past.T @ loss[j])
                fisher += weight * ((past.T * var[j]) @ past)
            beta = np.linalg.solve(fisher + penalty, stat)
        elif i == 0:
            beta = np.zeros(dim)
        cur = f[i].astype(float)
        delta[i] = cur @ beta
        start = mature[i]
        last = update[i]
    return expit(logits(p) + delta.clip(-cap, cap))


def temporal(t, p):
    theta = t % 86400 * (2.0 * np.pi / 86400)
    dow = (t // 86400 + 3) % 7
    c = np.column_stack(
        [
            np.sin(theta),
            np.cos(theta),
            np.sin(2 * theta),
            np.cos(2 * theta),
            np.sin(3 * theta),
            np.cos(3 * theta),
            dow >= 5,
            dow == 0,
        ]
    )
    return np.broadcast_to(c[:, None, :], p.shape + (c.shape[1],)).astype("f") / 2.0


def bases(t, p):
    n, a = p.shape
    ac = np.broadcast_to(np.eye(a, dtype="f"), (n, a, a))
    prob = np.stack([np.ones_like(p), (logits(p) - logit(0.2)) / 4.0, p - 0.2], axis=-1)
    time = temporal(t, p)
    return {"level": prob.astype("f"), "asset": ac, "time": time}


def baseline(
    t, p, target, fields=("level", "asset", "time"), half=14 * 24, prior=32.0, daily=False
):
    d = bases(t, p)
    x = np.concatenate([d[k] for k in fields], axis=-1)
    # A shared coefficient receives all symbols at once. Prevent a few synchronous
    # market-wide surprises from counting as dozens of independent observations.
    weights = dict(level=4.0, asset=1.0, time=4.0)
    lam = np.concatenate([np.repeat(prior * weights[k], d[k].shape[-1]) for k in fields])
    return adjust(t, p, target, x, half=half, prior=lam, date_only=daily)
