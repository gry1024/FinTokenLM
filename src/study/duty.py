"""Time allocation of a per-client daily review quota. NumPy, no labels.

Calibrate once with publication-side probability history via public_thresholds.
Never pass the current day's future probabilities to the online planner.
"""
from __future__ import annotations
import numpy as np

HOURS = 24


def _positive_excess(sorted_sample, point):
    """E[(sample - point)+], with no broadcast of sample x deployment rows."""
    s = sorted_sample
    c = np.r_[0., np.cumsum(s)]
    j = np.searchsorted(s, point)
    return ((c[-1]-c[j])-(len(s)-j)*point)/len(s)


def public_reference(t, p, smooth_days=12.):
    """Time x senders, UTC second timestamps, already wholly in calibration."""
    t, p = np.asarray(t), np.asarray(p, float)
    if p.ndim != 2 or len(t) != len(p) or (t % 3600).any():
        raise ValueError("expected settled on-the-hour calibration forecasts")
    hour = (t//3600)%24
    pooled = np.sort(p.ravel())
    ref = []
    for h in range(HOURS):
        obs = p[hour == h]
        if len(obs)==0:
            raise ValueError("reference must include each UTC hour")
        ref.append((np.sort(obs.ravel()), pooled, len(obs)/(len(obs)+smooth_days)))
    return ref


def _thresholds(ref, capacity, past=None, prior_days=7.):
    """One prior day's updates are allowed only after all its forecasts were issued."""
    n = 1 if past is None else past.shape[-1]
    out = np.empty((24,n,capacity))
    future = np.zeros((n,capacity+1))
    for h in range(23,-1,-1):
        point = future[:,1:]-future[:,:-1]
        out[h] = point
        sample, pool, ratio = ref[h]
        excess = (ratio*_positive_excess(sample,point)
                  +(1-ratio)*_positive_excess(pool,point))
        if past is not None and len(past):
            local = np.maximum(past[:,h,:,None] - point[None], 0.).sum(0)
            excess = (prior_days*excess+local)/(len(past)+prior_days)
        future[:,1:] += excess
    return out


def public_thresholds(t, p, capacity=12, smooth_days=12.):
    """One common table, shape (24, capacity). No receiver data needed."""
    ref = public_reference(t, p, smooth_days)
    return _thresholds(ref, capacity)[:,0]


def decide(prob, utc_hour, left, table):
    """One hour. left and prob have one entry per market; no panel look-ahead."""
    left = np.asarray(left, int)
    now = np.asarray(prob)
    idx = (left-1).clip(min=0)
    row = np.asarray(table)[utc_hour]
    threshold = row[idx] if row.ndim == 1 else row[np.arange(len(idx)),idx]
    select = (left > 0) & ((now >= threshold) | (left >= 24-utc_hour))
    return select, left-select


def dispatch_day(today, table, quotas=(1,2,3,4,6,8,12)):
    """Replay one day one UTC hour at a time. Each quota is a separate counterfactual."""
    today = np.asarray(today)
    m = today.shape[1]
    slots = np.asarray(quotas, int)
    left = np.broadcast_to(slots, (m,len(slots))).copy()
    selected = np.zeros((24,m,len(slots)),bool)
    forced = np.zeros_like(selected)
    for h in range(24):
        cuts = table[h]
        j = (left-1).clip(min=0)
        bound = cuts[j] if cuts.ndim==1 else cuts[np.arange(m)[:,None],j]
        must = left >= (24-h)
        forced[h] = must
        selected[h] = (left>0) & (must | (today[h,:,None] >= bound))
        left -= selected[h]
    if left.any():
        raise RuntimeError("quota not exhausted")
    return selected, forced


def dispatch(p, ref, quotas=(1,2,3,4,6,8,12), online=False, prior_days=7.):
    """Reproduce daily choices; p is day x hour x market. Never reads outcomes."""
    p = np.asarray(p)
    cap = max(quotas)
    picks, forced = [], []
    fixed = _thresholds(ref,cap)[:,0] if isinstance(ref, list) else np.asarray(ref)
    for d in range(len(p)):
        tab = _thresholds(ref,cap,p[:d],prior_days) if online and d else fixed
        a,b = dispatch_day(p[d],tab,quotas)
        picks.append(a)
        forced.append(b)
    return np.asarray(picks), np.asarray(forced)
