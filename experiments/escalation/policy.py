"""Causal quota and application-byte accounting. No labels or X scores in this file."""
import numpy as np

SHORT=("word","base","ratio","shape")
REQ=32
HEADER=64
XH=12*(64*2+4)       # one hour, 12 blocks (64 FP16, realized scale FP32)
XDAY=HEADER+24*XH
UNIT=24


def choose(score,symbols,k):
    """Take k in each row. Alphabetical ties also work after roster deletions."""
    order=np.argsort(symbols)
    right=np.argsort(-score[...,order],axis=-1,kind="stable")
    rank=np.empty_like(right)
    np.put_along_axis(rank,order[right],np.broadcast_to(np.arange(len(order)),right.shape),axis=-1)
    return rank<np.asarray(k)[...,None]


def dispatch(t,symbols,p,denom=8,mode="uncertain",ipd=None):
    """p[T,A] is the *available* short-code probability, including pending issues.
    With random ranking return inclusion probabilities, not a blend probability.
    All calculations except the cached rule work independently within each t.
    """
    n=np.isfinite(p).sum(1)
    k=n//denom
    if mode=="random":
        return np.isfinite(p)*(k/np.maximum(n,1))[:,None]
    if mode=="risk":
        return choose(p,symbols,k)
    if mode=="disagree":
        return choose(abs(p-ipd),symbols,k)
    upper=p*(1-p)
    if mode=="uncertain":
        return choose(upper,symbols,k)
    if mode!="cache":
        raise KeyError(mode)
    # The only stateful route. Prior issue time of each selected market stays
    # local and gets discarded at the monthly feature/model change.
    months=t.astype("datetime64[s]").astype("datetime64[M]")
    last=np.zeros(len(symbols),dtype="i8")
    take=np.zeros_like(p,dtype=bool)
    for i,stamp in enumerate(t):
        if i==0 or months[i]!=months[i-1]:
            last.fill(0)
        cost=REQ+HEADER+XH*np.minimum((stamp-last)//3600,UNIT)
        take[i]=choose(upper[i]/cost,symbols,k[i])
        last[take[i]]=stamp
    return take


def delta_hours(t,take,window=24):
    """Billed hours per request. At a month change we need a cold start."""
    take=np.asarray(take,dtype=bool)
    months=t.astype("datetime64[s]").astype("datetime64[M]")
    index=np.arange(1,len(t)+1)[:,None]
    prev=np.maximum.accumulate(index*take,axis=0)
    prev=np.vstack([np.zeros_like(prev[:1]),prev[:-1]])-1
    delta=(t[:,None]-t[prev])//3600
    cold=(prev<0)|(months[prev]!=months[:,None])
    return np.where(take,np.where(cold,window,np.minimum(window,delta)),0)


def expected_hours(t,q,window):
    """Uniform within time, independent across times. Each of the last window
    hours is needed if no request already fetched it in this version."""
    months=t.astype("datetime64[s]").astype("datetime64[M]")
    need=q.copy()
    total=q.copy()
    for j in range(1,window):
        # Within a version the grid is hourly. Missing markets have probability zero.
        need[j:]*=(1-q[:-j])*(months[j:]==months[:-j])[:,None]
        total[j:]+=need[j:]
    return total


def wire(t,take,push=False):
    """Return total bytes for deterministic lists or the random expectation."""
    random=take.dtype.kind=="f"
    calls=float(take.sum())
    fixed=HEADER+(0 if push else REQ)
    hours=expected_hours if random else delta_hours
    h=hours(t,take,UNIT)
    h25=hours(t,take,25)
    by_time=take.sum(1)*fixed+h.sum(1)*XH
    # Protocol for independent application frames per market/issue. For coded
    # blocks only the push stream is used here. A 25h compact bar needs warm-up.
    return dict(calls=round(calls),x_bytes=float(by_time.sum()),x_hours=float(h.sum()),
        x_no_reuse=round(calls*(fixed+XH*UNIT)),traffic_peak=float(by_time.max()),
        compact64=float(calls*fixed+h25.sum()*12*13*8),
        compact32=float(calls*fixed+h25.sum()*12*13*4),
        short19=int(calls*fixed+np.ceil(h*12*19/8).sum()) if push else None,
        short14=int(calls*fixed+np.ceil(h*12*14/8).sum()) if push else None)
