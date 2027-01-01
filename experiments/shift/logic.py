"""Replay a month of synchronized hourly forecasts without a future listing mask."""
from dataclasses import dataclass
import numpy as np

HOUR = 3600
PRIMARY = ("T-W", "T-IPD")
CLASSES = ("hit", "late", "repeat", "censored", "false", "pending")


@dataclass
class Team:
    t: np.ndarray
    assets: np.ndarray
    p: dict
    visible: np.ndarray
    calm: np.ndarray
    prev: np.ndarray
    y: np.ndarray
    lead: np.ndarray
    first: np.ndarray
    root: np.ndarray
    full: np.ndarray

    @property
    def active(self):
        return self.visible.any(1)


def rosters(assets):
    """Keep original, pre-screened order. No ranking by test availability."""
    x = np.asarray(assets)
    if len(x) not in (16,32) or len(np.unique(x)) != len(x):
        raise ValueError("expected 16 or 32 unique markets")
    return [np.arange(i,len(x),len(x)//16) for i in range(len(x)//16)]


def rolling(z):
    values = np.cumsum(np.pad(z, ((0,0),(0,0),(1,0))), axis=2)
    return np.sqrt(np.maximum(0.,values[...,12:]-values[...,:-12]))


def group(time, names, p, rv, seen):
    """Inputs are one team-month. rv is normalized, shape (T,16,13).

    rv[...,0] is (t,t+5m]. Missing future blocks stay NaN. seen specifies
    whether the tape covers t, regardless of whether it covers t+65m.
    """
    time=np.asarray(time,dtype="i8")
    z=np.square(np.asarray(rv,float))
    if len(names)!=16 or z.shape!=(len(time),16,13) or np.any(np.diff(time)!=HOUR):
        raise ValueError("need a continuous hourly team-month with 16 fixed columns")
    visible=np.array(seen,dtype=bool,copy=True)
    visible[:2]=False
    # Only use data available by t. In particular, t-1h's 13th block ends at t+5m.
    prior=rolling(np.concatenate([z[:-2,:,:12],z[1:-1,:,:12]],axis=2))
    calm=np.zeros_like(visible)
    if not np.isfinite(prior[visible[2:]]).all():
        raise ValueError("interior hole in a visible market's history")
    calm[2:]=visible[2:] & (prior<=1.).all(2)
    prev=np.full(visible.shape,np.nan)
    prev[2:]=prior[:,:,-1]
    for key,x in p.items():
        if not np.isfinite(x[visible]).all():
            raise ValueError(f"missing issue probability for {key}")
    # The following fields belong to the settlement side only.
    y=np.sqrt(z[:,:,1:].sum(2))
    hit=y>1.
    if np.any(np.isfinite(y[2:]) & ~visible[2:]):
        raise ValueError("settlement without an issue-time tape")
    start=np.zeros_like(visible)
    start[2:]=hit[2:] & ~hit[:-2] & ~hit[1:-1]
    first=calm & start
    root=np.full(y.shape,-1,"i4")
    for i,j in zip(*np.nonzero(hit & visible)):
        if start[i,j]:
            root[i,j]=i*len(names)+j
        else:
            root[i,j]=root[i-(1 if hit[i-1,j] else 2),j]
    lead=np.zeros_like(root)
    crossed=rolling(np.concatenate([z[:-1,:,:12],z[1:]],axis=2))[:,:,1:]>1.
    lead[1:]=np.where(crossed.any(2),5*(1+crossed.argmax(2)),0)
    if np.any(lead[first]<10):
        raise ValueError("first crossing clock mismatch")
    complete=(visible&np.isfinite(y)).all(1)
    shift=time//(6*HOUR)
    _,key=np.unique(shift,return_inverse=True)
    full=np.bincount(key,weights=complete.astype(int))[key]==6
    return Team(time,np.asarray(names),p,visible,calm,prev,y,lead,first,root,full)


@dataclass
class Schedule:
    picked: np.ndarray
    left: np.ndarray
    rankable: np.ndarray


def dispatch(time,names,calm,score,mode):
    """One-hour-at-a-time dispatcher. No outcomes or future mask accepted."""
    if mode not in ("desk","fixed"):
        raise ValueError(mode)
    fixed=mode=="fixed"
    order=np.argsort(names)
    picked=np.full(len(time),-1,"i2")
    left=np.zeros(len(time),"i1")
    num=np.zeros(len(time),"i2")
    free=np.zeros(len(names),"i8")
    old=None
    for i,t in enumerate(time):
        shift=t//(6*HOUR)
        if shift!=old:
            remaining=2
            old=shift
        left[i]=remaining
        if fixed and t%(3*HOUR):
            continue
        valid=calm[i] & (t>=free)
        if not fixed:
            valid &= score[i]>=.10
        num[i]=valid.sum()
        if remaining==0 or not num[i]:
            continue
        rank=order[valid[order]]
        j=rank[np.argmax(score[i,rank])]
        picked[i]=j
        remaining-=1
        free[j]=t+3*HOUR
    return Schedule(picked,left,num)


def settle(d,model,mode):
    """Do not reschedule the unresolved last alert. Count the staff cost."""
    score=d.prev if model=="prev" else d.p[model]
    issue=dispatch(d.t,d.assets,d.calm,score,mode)
    records=[]
    known=set()
    for i in np.flatnonzero(issue.picked>=0):
        j=issue.picked[i]
        y=d.y[i,j]
        key=int(d.root[i,j])
        if not np.isfinite(y):
            status="pending"
        elif y<=1:
            status="false"
        elif d.first[i,j]:
            status="hit"
        elif key<0:
            status="censored"
        elif key in known:
            status="repeat"
        else:
            status="late"
        if key>=0:
            known.add(key)
        records.append(dict(t=int(d.t[i]),market=str(d.assets[j]),model=model,mode=mode,
            full=int(d.full[i]),score=float(score[i,j]),prev=float(d.prev[i,j]),
            before=int(issue.left[i]),contenders=int(issue.rankable[i]),outcome=status,
            y=float(y) if np.isfinite(y) else None,lead=int(d.lead[i,j]) if status=="hit" else None))
    return records
