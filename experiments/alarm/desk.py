"""Causal alerting policy and episode-level accounting. Inputs use Unix seconds.

The small dispatch API cannot access future labels. ground_truth and windows
run offline; only the past portion returned by windows may enter dispatch.
"""
from dataclasses import dataclass
import numpy as np

HOUR = 3600
NAMES = ("off", "busy", "below", "cooling", "quota", "outranked", "reviewed")
MODELS = ("T-W", "T-IPD", "T-X", "T-XW", "T-K", "trade", "candle", "simple",
          "har", "R", "R+W", "R+vol")
PAIRS = (("T-W","T-IPD"), ("T-W","T-X"), ("T-W","T-K"), ("T-W","simple"),
         ("T-W","trade"), ("T-XW","T-X"), ("R+W","R"), ("R+W","R+vol"))


@dataclass(frozen=True)
class Rule:
    calm_only: bool = True
    threshold: float = .10
    cooldown_h: int = 3
    per_shift: int | None = 2
    fixed: int | None = None


PRIMARY = Rule()
RULES = dict(all=Rule(False,.10,0,None), cool=Rule(False,.10,3,None),
             capped=Rule(False), calm=Rule(True,.10,0,None), calm_cool=Rule(True,.10,3,None),
             desk=PRIMARY, desk20=Rule(True,.20),
             **{f"fixed{i}":Rule(True,-np.inf,0,None,i) for i in range(3)})


def ready(time):
    """Two hours of complete history required. Never condition on future continuity."""
    t = np.asarray(time, dtype="i8")
    if np.any(t % HOUR) or np.any(np.diff(t) < HOUR):
        raise ValueError("need strictly increasing whole UTC hours")
    ok = np.zeros(len(t),bool)
    ok[2:] = t[2:] - t[:-2] == 2 * HOUR
    return ok


def windows(time, rv, gate=1.):
    """Normalize five-minute block RV. rv[t, symbol, 0:13] runs (t,t+65m].

    Returns 13 trailing hourly RVs ending -60,-55,...,0; 13 ending +5,...,+65;
    cumulative RV from +5 to +65; and the timing of the first observed crossing.
    """
    rv = np.asarray(rv,float)
    if rv.ndim != 3 or rv.shape[0] != len(time) or rv.shape[2] != 13:
        raise ValueError("rv must have shape (origins, markets, 13)")
    z = np.square(rv / np.broadcast_to(gate,rv.shape[:2])[...,None])
    def rolling(x):
        total = np.cumsum(np.pad(x,((0,0),(0,0),(1,0))),axis=2)
        return np.sqrt(np.maximum(0., total[...,12:]-total[...,:-12]))
    history = np.zeros_like(z)
    history[2:] = rolling(np.concatenate((z[:-2,:,:12],z[1:-1,:,:12]),axis=2))
    ok = ready(time)
    history[~ok] = np.nan
    follow = np.zeros_like(z)
    follow[1:] = rolling(np.concatenate((z[:-1,:,:12],z[1:]),axis=2))[...,1:]
    follow[~ok] = np.nan
    cumulative = np.sqrt(np.cumsum(z[:,:,1:],axis=2))
    def when(x, delay):
        seen = x > 1.
        return np.where(seen.any(2),np.argmax(seen,2)*5+delay,0).astype("i2")
    return dict(history=history, follow=follow, cumulative=cumulative,
                calm=np.all(history<=1.,axis=2), lead=when(follow,5),
                build=when(cumulative,10))


@dataclass
class Chain:
    available: np.ndarray
    event: np.ndarray
    onset: np.ndarray
    clean: np.ndarray
    root: np.ndarray
    calm: np.ndarray
    lead: np.ndarray
    build: np.ndarray
    y: np.ndarray


def ground_truth(time, y, calm, lead, build=None):
    """Clusters bridge at most one non-exceedance. root=-1 means left-censored."""
    ok = ready(time)
    y = np.asarray(y,float)
    calm = np.asarray(calm,bool) & ok[:,None]
    hit = y>1.
    origin = np.full(y.shape,-1,dtype="i4")
    # A missing hour breaks every chain. IDs refer to the first alertable
    # interval's flat index; a pre-window origin remains left-censored.
    onset = np.zeros_like(hit)
    for i,j in zip(*np.nonzero(hit)):
        if not ok[i]:
            continue
        if hit[i-1,j]:
            origin[i,j] = origin[i-1,j]
        elif hit[i-2,j]:
            origin[i,j] = origin[i-2,j]
        else:
            origin[i,j] = i * y.shape[1] + j
            onset[i,j] = True
    clean = calm & onset
    lead = np.asarray(lead)
    if np.any(lead[clean] < 10) or np.any(lead[clean] > 65):
        raise ValueError("clean onset requires the first rolling crossing after the buffer")
    if build is None:
        build = np.full_like(lead,np.nan,dtype=float)
    return Chain(np.broadcast_to(ok[:,None],y.shape),hit & ok[:,None],onset,
                 clean,origin,calm,lead,np.asarray(build),y)


@dataclass
class Dispatch:
    reason: np.ndarray
    left: np.ndarray

    @property
    def called(self):
        return self.reason == 6


def dispatch(time, names, p, calm, rule=PRIMARY, priority=None):
    """Input-only dispatcher. Rank just the markets visible in this row.

    p and calm are [time,market]. For fixed-hour review p can be any score.
    priority optionally overrides ranking while retaining the original threshold.
    Returns a per-cell decision code and the remaining slots BEFORE each row.
    """
    t = np.asarray(time,dtype="i8")
    p = np.asarray(p,float)
    ok = ready(t)
    if p.shape != (len(t),len(names)) or not np.isfinite(p[ok]).all():
        raise ValueError("incomplete forecast panel")
    if rule.fixed is not None:
        ok &= (t//HOUR)%3 == rule.fixed
    eligible = ok[:,None] & np.asarray(calm,bool) if rule.calm_only else np.broadcast_to(ok[:,None],p.shape)
    call = eligible & (p>=rule.threshold)
    reason = np.where(eligible, np.where(call,6,2), np.where(ok[:,None],1,0)).astype("i1")
    left = np.full(len(t),-1,dtype="i2")
    limited = rule.per_shift is not None
    pick_one = limited or rule.fixed is not None
    if not pick_one and not rule.cooldown_h:
        return Dispatch(reason,left)
    # np.argmax keeps the first exact tie in symbol order.
    order = np.argsort(np.asarray(names))
    score = p if priority is None else np.asarray(priority,float)
    active = np.where(call[:,order],score[:,order],-np.inf)
    reset = np.r_[True,np.diff(t)!=HOUR]
    shifts = t//(6*HOUR)
    free = np.zeros(len(names),dtype="i8")
    for i,h in enumerate(t):
        if reset[i]:
            free.fill(0)
        if limited:
            if reset[i] or shifts[i]!=shifts[i-1]:
                remaining=rule.per_shift
            left[i]=remaining
        if not ok[i]:
            continue
        row = reason[i]
        if rule.cooldown_h:
            row[(row==6)&(free>h)] = 3
        if limited and remaining==0:
            row[row==6] = 4
            continue
        if pick_one:
            scores = active[i]
            if rule.cooldown_h:
                scores[free[order]>h] = -np.inf
            k = np.argmax(scores)
            if scores[k] == -np.inf:
                continue
            row[row==6] = 5
            symbol=order[k]
            row[symbol]=6
            free[symbol]=h+rule.cooldown_h*HOUR
            if limited:
                remaining-=1
        elif rule.cooldown_h:
            free[row==6]=h+rule.cooldown_h*HOUR
    return Dispatch(reason,left)


def summary(c,d):
    """Partition every review into six disjoint outcomes. No benefit for repeats."""
    paid=d.called
    first = paid & c.clean
    other = paid & c.onset & ~c.clean
    true = paid & c.event
    settled = true & (c.root>=0)
    unique = np.unique(c.root[settled]).size
    n=int(paid.sum())
    k=int(first.sum())
    leads = c.lead[first]
    mid=lambda x:float(np.median(x)) if len(x) else None
    out=dict(checks=n,clean=k,other=int(other.sum()),late=unique-k-int(other.sum()),
        repeat=int(settled.sum())-unique,censored=int((true & ~settled).sum()),
        false=int((paid & ~c.event).sum()),events=int(true.sum()),unique=unique,
        gain10=10*k-n,gain5=5*k-n,gain20=20*k-n,
        hits_per_100=100*k/n if n else None,break_even=n/k if k else None,
        recall=k/c.clean.sum() if c.clean.any() else None,
        over2=int((first & (c.y>2)).sum()),median_lead=mid(leads),
        available_minutes=mid(leads-5),at_least_15=int((leads>=20).sum()),
        median_built=mid(c.build[first]))
    for i,name in enumerate(NAMES[1:-1],1):
        out["blocked_"+name]=int((d.reason==i).sum())
        out["miss_"+name]=int(((d.reason==i)&c.clean).sum())
    out["miss_off"]=int(((d.reason==0)&c.clean).sum())
    if n!=sum(out[k] for k in ("clean","other","late","repeat","censored","false")):
        raise ArithmeticError("review count mismatch")
    return out


def evaluate(time, names, y, p, rv, gate=1., rule=PRIMARY):
    """Evaluate one probability forecast. No framework imports or files required.

    time [T] UTC integer seconds; names [M]; p and y [T,M]. y must already
    be normalized by the market's risk threshold. rv [T,M,13] is raw 5m RV
    or normalized 5m RV if gate=1. Never splice unrelated panels directly.
    """
    w=windows(time,rv,gate)
    if not np.allclose(w["cumulative"][...,-1],y,atol=2.e-5,rtol=2.e-5):
        raise ValueError("y must describe +5m..+65m in units of gate")
    d=dispatch(time,names,p,w["calm"],rule)
    c=ground_truth(time,y,w["calm"],w["lead"],w["build"])
    z=summary(c,d)
    z.update(origins=int(c.available[:,0].sum()),opportunities=int(c.clean.sum()))
    if z["origins"]:
        z["gain10_per24"]=24*z["gain10"]/z["origins"]
    return z,d,c
