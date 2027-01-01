"""All paired comparisons preserve the contemporaneous cross-section.

In a historical panel that omits the final forecast at a month-end, fill the
missing hour with zero weight. Block lengths then refer to clock time. A drawer
never sees the identity of the method being evaluated.
"""

from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import norm
from engine.codec import GRID, AT, twcrps, quantile


def write(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))

    path.write_text(
        json.dumps(doc, ensure_ascii=False, default=convert, indent=1, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def safe(a, b):
    return None if abs(float(b)) < 1.0e-14 else float(a) / float(b)


def prob_scores(p, y):
    target = np.asarray(y) > 1.0
    p = np.asarray(p, dtype="d")
    z = p.clip(1.0e-6, 1.0 - 1.0e-6)
    return dict(brier=(p - target) ** 2, nll=-np.where(target, np.log(z), np.log1p(-z)))


def scores(law, y):
    law = np.asarray(law)
    if law.ndim == y.ndim:
        return prob_scores(law, y)
    p = law[..., AT]
    flat = law.reshape(-1, len(GRID))
    v = y.ravel()
    out = prob_scores(p, y)
    for k, s in [("crps", 0.0), ("tail", 1.0)]:
        out[k] = np.concatenate(
            [twcrps(flat[i : i + 4096], v[i : i + 4096], s) for i in range(0, len(v), 4096)]
        ).reshape(y.shape)
    q = quantile(law, 0.9)
    out.update(p90=q, over90=(y > q), pin90=(0.9 - (y < q)) * (y - q))
    return out


def operative(p, y, cost=10.0, effect=1.0):
    hit = np.asarray(y) > 1.0
    action = np.asarray(p) >= 1 / (cost * effect)
    # A non-preventable portion of the actual loss remains even after a review.
    return dict(
        alert=action,
        tp=action & hit,
        fp=action & ~hit,
        fn=~action & hit,
        expense=action + cost * (hit.astype(float) - effect * (hit & action)),
    )


def decisive(p, ref, y, cost=10.0, effect=1.0):
    a = operative(p, y, cost, effect)
    b = operative(ref, y, cost, effect)
    caught = a["tp"] & ~b["tp"]
    missed = ~a["tp"] & b["tp"]
    return dict(
        extra=int(a["alert"].sum() - b["alert"].sum()),
        added=int(caught.sum()),
        missed=int(missed.sum()),
        saved=float((b["expense"] - a["expense"]).sum()),
    )


def top(p, y, k=2):
    idx = np.argsort(-np.asarray(p), axis=1, kind="stable")[:, :k]
    return np.take_along_axis(y > 1.0, idx, axis=1).sum(1)


def calibration(p, y, nbins=10):
    x = np.asarray(p).ravel().astype(float)
    t = np.asarray(y).ravel() > 1.0
    ix = np.minimum(np.floor(x * nbins).astype(int), nbins - 1)
    n = np.bincount(ix, minlength=nbins)
    a = np.bincount(ix, weights=x, minlength=nbins)
    b = np.bincount(ix, weights=t, minlength=nbins)
    return dict(n=n, expected=a, observed=b, ece=np.abs(a - b).sum() / max(1, len(ix)))


@lru_cache(maxsize=24)
def starts(length, block, reps, seed):
    return np.random.default_rng(seed).integers(
        length, size=(reps, (length + block - 1) // block), dtype=np.int32
    )


def sums(x, index, size):
    n = len(x)
    ext = np.concatenate((x, x[:size]), axis=0)
    cs = np.r_[0.0, ext.cumsum(dtype=float)]
    extra = index.shape[1] * size - n
    agg = (cs[index + size] - cs[index]).sum(1)
    if extra:
        agg -= cs[index[:, -1] + size] - cs[index[:, -1] + size - extra]
    return agg


def align(time, delta=3600):
    ix = (np.asarray(time, dtype="i8") - int(time[0])) // delta
    if len(ix) > 1 and (np.any(np.diff(ix) <= 0) or (np.asarray(time) - time[0] - ix * delta).any()):
        raise ValueError("need one group per unique timestamp in increasing order")
    return ix, int(ix[-1]) + 1


def paired(loss, baseline, time, blocks=(24, 72, 168), reps=6000, seed=22017, step=3600):
    """Positive means the tested approach has less loss. NaNs are masked in pairs."""
    x = np.asarray(loss, float)
    y = np.asarray(baseline, float)
    if x.ndim == 1:
        x, y = x[:, None], y[:, None]
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = [np.where(mask, v, 0.0) for v in [x, y]]
    n = int(mask.sum())
    if not n:
        return dict(n=0)
    ix, length = align(time, step)

    def embed(v):
        out = np.zeros(length)
        out[ix] = np.sum(v, axis=1)
        return out

    a, b = embed(x), embed(y)
    w = embed(mask)
    d = b - a
    delta = d.sum() / n
    gain = safe(d.sum() * 100, b.sum())
    omit = []
    if x.shape[1] > 1:
        num = d.sum() - (y - x).sum(0)
        den = b.sum() - y.sum(0)
        omit = (num[den > 1.0e-14] * 100 / den[den > 1.0e-14]).tolist()
    stat = dict(
        n=n,
        model=x.sum() / n,
        reference=y.sum() / n,
        absolute=delta,
        percent=gain,
        wins=int(((y - x).sum(0) > 0).sum()),
        assets=int(mask.any(0).sum()),
        loo=[min(omit), max(omit)] if omit else None,
        blocks={},
    )
    for block in blocks:
        m = min(length, max(1, int(block * 3600 // step)))
        if m == length:
            continue
        j = starts(length, m, reps, seed + m)
        nn = sums(w, j, m)
        sd = sums(d, j, m)
        sb = sums(b, j, m)
        good = nn > 0
        valid = good & (sb > 1.0e-14)
        draw = sd[good] / nn[good]
        interval = np.quantile(draw, [0.025, 0.975])
        ratio = np.quantile(100 * sd[valid] / sb[valid], [0.025, 0.975]) if valid.any() else None
        # Descriptive centered block-bootstrap test. Do not report a normal test as a paired t test.
        p = (1 + np.sum(np.abs(draw - delta) >= abs(delta))) / (1 + len(draw))
        stat["blocks"][str(block)] = dict(absolute=interval, percent=ratio, p=p)
    return stat


def holm(ps):
    p = np.asarray(ps, float)
    ix = np.argsort(p)
    out = np.empty_like(p)
    out[ix] = np.minimum(1.0, np.maximum.accumulate(p[ix] * np.arange(len(p), 0, -1)))
    return out
