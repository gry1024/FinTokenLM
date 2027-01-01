"""Causal policy. There are no settlement fields anywhere in this module."""
from collections import deque
from dataclasses import dataclass
import numpy as np

HOUR=3600
DAY=24*HOUR
BACK=28
MODES=("reserve","first","fixed","threshold")
ARMS=("T-W","T-IPD","T-X","T-XW","T-K","R","R+W","R+vol","prev")
WORK=15
BUFFER=5


class Memory:
    """Top calm score for each previous issue, before analyst-specific cooldown."""
    def __init__(self):
        self.by_hour=[deque() for _ in range(24)]

    def continuation(self,clock):
        """At shift start, forecast the best attainable score if we pass now."""
        value=np.zeros(len(ARMS))
        future=np.empty((len(clock),len(ARMS)))
        for i in reversed(range(len(clock))):
            t=int(clock[i])
            bucket=self.by_hour[t//HOUR%24]
            while bucket and bucket[0][0]<t-BACK*DAY:
                bucket.popleft()
            if not bucket or bucket[-1][0]>=clock[0]:
                raise ValueError("need earlier, same-hour observations only")
            prior=np.stack([x for _,x in bucket])
            future[i]=value
            value=np.maximum(prior,value).mean(0)
        return future

    def archive(self,clock,calm,scores):
        for t,eligible,x in zip(clock,calm,scores):
            best=np.max(x[eligible],axis=0) if eligible.any() else np.zeros(len(ARMS))
            self.by_hour[int(t)//HOUR%24].append((int(t),best))


@dataclass(slots=True)
class Choice:
    slot: int
    market: int
    score: float | None
    bar: float
    steps: list


def dispatch(clock,assets,calm,scores,hurdles,free,mode,arm,keep=False):
    """Choose NOW, wait, or do routine work on the booked turn with no candidate.

    clock only contains preannounced calendar times. free records prior paid
    market choices and is advanced at most once. Lexical ties are deterministic.
    """
    order=np.argsort(assets)
    steps=[]
    for i,t in enumerate(clock):
        eligible=calm[i] & (free<=t)
        candidates=order[eligible[order]]
        j=int(candidates[np.argmax(scores[i,candidates])]) if len(candidates) else -1
        best=float(scores[i,j]) if j>=0 else None
        final=i+1==len(clock)
        bar=0.
        if mode=="reserve":
            bar=float(hurdles[i])
            due=final or (j>=0 and best>=bar)
        elif mode=="threshold":
            bar=0. if final else (.8 if arm=="prev" else .1)
            due=final or (j>=0 and best>=bar)
        elif mode=="first":
            due=i==0
        elif mode=="fixed":
            due=t//HOUR%6==3
        else:
            raise KeyError(mode)
        if keep:
            steps.append(dict(t=int(t),asset=str(assets[j]) if j>=0 else None,
                 top=round(best,7) if j>=0 else None,wait=round(bar,7),used=bool(due)))
        if due:
            if j>=0:
                free[j]=t+3*HOUR
            return Choice(i,j,best,bar,steps)
    raise ValueError("scheduled issue time missing")
