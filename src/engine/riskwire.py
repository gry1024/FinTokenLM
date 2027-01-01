"""Portable one-way risk feed. Requires only NumPy. No file or network I/O.

One call at the start of each five-minute slot. A sender sees only the forecast for
that slot. Receiver.step needs only its shared Codec, the clock and that slot's bytes.
Labels enter exclusively through score(). See README.md for the byte accounting.
"""
import numpy as np

GATE=8.754667034436032
DEFAULT=("word","mean","fixed","spread","event","scalar","float16")
METHODS=DEFAULT+("alert","scalar_hybrid","scalar_alert")
STEP=300
N=16

class Codec:
    """Shared data and deterministic slot schedule, independent of future forecasts."""
    def __init__(self,assets,book,levels,budget=32,gate=GATE,method="word"):
        self.assets=tuple(map(str,assets))
        self.levels=l=np.asarray(levels,dtype=float)
        if len(set(self.assets))!=N or len(self.assets)!=N:
            raise ValueError("need exactly 16 distinct assets in a stable order")
        if method not in METHODS or budget not in (16,32):
            raise ValueError("unknown method or budget (16 or 32)")
        if l.ndim!=1 or not np.all(np.diff(l)>0) or not np.isfinite(l).all():
            raise ValueError("levels must be a finite strictly increasing grid")
        self.j=int(np.argmin(abs(l-gate)))
        if gate<=0 or not np.isclose(l[self.j],gate,rtol=1e-7):
            raise ValueError("gate must lie on the supplied grid")
        self.gate=float(gate)
        self.w=np.r_[np.diff(l),0.]/2+np.r_[0.,np.diff(l)]/2
        self.budget=int(budget)
        self.method=method
        self.scalar=method in ("scalar","scalar_hybrid","scalar_alert","float16")
        self.book=None
        if not self.scalar:
            self.book=b=np.asarray(book,dtype=float)
            if b.shape!=(256,len(l)) or not np.all((b>=0)&(b<=1)) or not np.all(np.diff(b)<=1e-6):
                raise ValueError("book must be 256 monotone exceedance curves")
            if method=="mean":
                self.grid=np.linspace(np.log(.02),np.log(32.),256)
                mu=b@self.w/gate
                order=np.argsort(mu)
                x=np.log(np.maximum(mu[order],1e-20))
                self.book=np.stack([np.interp(self.grid,x,row) for row in b[order].T],axis=1)
        self.periodic=method in ("fixed","spread","float16")
        self.width=2 if method=="float16" else 1
        self.fixed=self.budget if self.periodic else 0 if method in ("event","scalar") else self.budget//2
        self.quota=(self.budget-self.fixed)//2
        self.stamps={}
        count=self.fixed//self.width
        for h in range(2):
            pattern=[[] for _ in range(12)]
            for i in range(count):
                slot=(i//16)*(192//budget) if method=="fixed" else 12*i//count
                pattern[slot].append((h*count+i)%N)
            self.stamps[h]=pattern

    def payload(self,p,ids):
        if self.method=="float16":
            return p[:,self.j].astype("<f2")
        if self.scalar:
            return np.rint(p[:,self.j]*255).astype(np.uint8)
        if self.method=="mean":
            z=np.log(np.maximum(.02,p@self.w/self.gate))
            return np.rint(np.interp(z,self.grid,np.arange(256))).astype(np.uint8)
        ids=np.asarray(ids)
        if ids.shape!=(N,) or ids.dtype.kind not in "ui" or np.any(ids<0) or np.any(ids>255):
            raise ValueError("word modes need one code in [0,255] per asset")
        return ids.astype(np.uint8,copy=True)

    def risk(self,state):
        if self.method=="float16":
            return state.astype(float)
        return state/255. if self.scalar else self.book[state,self.j]

    def gain(self,p,old,new):
        if self.scalar:
            q,r,z=self.risk(old),self.risk(new),p[:,self.j]
            gain=(q-r)*(q+r-2*z)
            if self.method=="scalar_alert":
                before=((q>=.2)!=(z>=.2)).astype(float)
                after=((r>=.2)!=(z>=.2)).astype(float)
                gain+=abs(z-.2)*(before-after)
            return gain
        q,r=self.book[old],self.book[new]
        score=((q-r)*(q+r-2*p))@self.w
        if self.method!="alert":
            return score
        q,r,z=q[:,self.j],r[:,self.j],p[:,self.j]
        before=((q>=.2)!=(z>=.2)).astype(float)
        after=((r>=.2)!=(z>=.2)).astype(float)
        return score/self.gate+(q-r)*(q+r-2*z)+abs(z-.2)*(before-after)

class _Clock:
    def __init__(self,codec):
        self.c=codec
        self.start=None
        self.last=None
        self.sent=0
        self.state=None

    def tick(self,t):
        t=int(t)
        if self.start is None:
            if t%3600:
                raise ValueError("first frame must be on a UTC hour boundary")
            self.start=t
        elif t!=self.last+STEP:
            raise ValueError("missing or unordered frame, restart with a snapshot")
        self.last=t
        h,j=divmod((t-self.start)//STEP,12)
        if not j:
            self.sent=0
        return h,j,self.c.stamps[(h-1)%2][j] if h else []

class Sender(_Clock):
    def __init__(self,codec):
        super().__init__(codec)
        self.history=np.zeros((12,N))

    def step(self,t,p,ids=None):
        """Return the complete current frame. Never asked for the next observation."""
        c=self.c
        p=np.asarray(p)
        if p.shape!=(N,len(c.levels)) or not np.all((p>=0)&(p<=1)):
            raise ValueError("expected a 16 by levels probability matrix")
        new=c.payload(p,ids)
        h,j,regular=self.tick(t)
        if not h and not j:
            self.state=new.copy()
        if not j and not c.periodic:
            self.threshold=np.quantile(self.history,.95)
        self.state[regular]=new[regular]
        frame=bytearray(new[regular].tobytes())
        if not c.periodic:
            gain=c.gain(p,self.state,new)
            self.history[j]=gain
            if h:
                target=(j+1)*c.quota//12
                room=min(c.quota,target+2)-self.sent
                order=np.argsort(-gain,kind="stable")
                valid=order[(gain[order]>0)&(new[order]!=self.state[order])]
                n=min(room,max(0,target-self.sent,int(np.sum(gain[valid]>self.threshold))))
                for a in valid[:n]:
                    frame.extend([j*16+int(a),int(new[a])])
                    self.state[a]=new[a]
                    self.sent+=1
        if not h and not j:
            return new.tobytes()
        return bytes(frame)

class Receiver(_Clock):
    def step(self,t,frame):
        """Return a 16-vector of received states and a 16-vector update mask."""
        c=self.c
        h,j,regular=self.tick(t)
        if not h and not j:
            regular=list(range(N))
        size=len(regular)*c.width
        extra=len(frame)-size
        if extra<0 or extra%2 or (not h and extra):
            raise ValueError("invalid frame length for this slot")
        self.sent+=extra//2
        if self.sent>min(c.quota,(j+1)*c.quota//12+2):
            raise ValueError("hourly or intrahour burst limit exceeded")
        raw=np.frombuffer(frame[:size],dtype="<f2" if c.width==2 else np.uint8)
        if c.width==2 and not np.all((raw>=0)&(raw<=1)):
            raise ValueError("invalid transmitted probability")
        if self.state is None:
            self.state=raw.copy()
        changed=np.zeros(N,dtype=bool)
        changed[regular]=True
        self.state[regular]=raw
        for i in range(size,len(frame),2):
            slot,a=divmod(frame[i],N)
            if slot!=j or changed[a]:
                raise ValueError("timestamp mismatch or repeated asset")
            self.state[a]=frame[i+1]
            changed[a]=True
        return self.state.copy(),changed

def transmit(codec,t,probs,ids=None):
    sender=Sender(codec)
    if len(t)!=len(probs) or (ids is not None and len(ids)!=len(t)):
        raise ValueError("unaligned sender inputs")
    return [sender.step(t[i],probs[i],None if ids is None else ids[i]) for i in range(len(t))]

def decode(codec,t,frames):
    receiver=Receiver(codec)
    if len(frames)!=len(t) or not len(t):
        raise ValueError("need one frame per five-minute clock, including empty frames")
    states=np.empty((len(t),N),dtype="<f2" if codec.width==2 else np.uint8)
    updates=np.zeros_like(states,dtype=bool)
    for i,stamp in enumerate(t):
        states[i],updates[i]=receiver.step(stamp,frames[i])
    clock=np.arange(len(t),dtype=np.int32)[:,None]
    age=(clock-np.maximum.accumulate(np.where(updates,clock,0),axis=0))*5
    return dict(state=states,updated=updates,p=codec.risk(states),age=age)

def episodes(active,alarms):
    """Return (start position, asset column, minutes) with non-detection capped at 60."""
    result=[]
    for a in range(N):
        pos=np.flatnonzero(active[:,a])
        if not len(pos):
            continue
        for j in pos[np.r_[True,np.diff(pos)>12]]:
            if j>=12 and j+12<=len(active):
                match=np.flatnonzero(active[j:j+12,a]&alarms[j:j+12,a])
                result.append((int(j),a,int(match[0])*5 if len(match) else 60))
    return sorted(result)

def _delays(active,alarms):
    times=[u for _,_,u in episodes(active,alarms)]
    return dict(episodes=len(times),found=len(times)-times.count(60),immediate=times.count(0),
                lag=float(np.mean(times)) if times else None,minutes=sum(times))

def score(codec,t,probs,y,received,frames):
    """Only this pass uses outcomes. For comparability, the cold-start hour is excluded."""
    t=np.asarray(t,dtype=np.int64)
    y=np.asarray(y)
    if len(t)<=12 or y.shape!=(len(t),N) or not np.isfinite(y).all() or np.any(y<0):
        raise ValueError("expected aligned nonnegative outcomes and more than one hour")
    c=codec
    truth=y[12:]>c.gate
    q=received["p"][12:]
    alarm=q>=.2
    sender=probs[12:,:,c.j]>=.2
    age=received["age"][12:]
    order=np.argsort(-q,axis=1,kind="stable")[:,:2]
    top=np.take_along_axis(truth,order,axis=1)
    alerts=int(alarm.sum())
    hits=int((alarm&truth).sum())
    missed=int((~alarm&sender).sum())
    stale=int((alarm&~sender).sum())
    at=np.asarray(t[12:])//86400
    days,ix=np.unique(at,return_inverse=True)
    daily={"brier":np.bincount(ix,weights=((q-truth)**2).sum(1))}
    if not c.scalar:
        ratio=c.levels/c.gate
        extra=(ratio>=.5-1e-8)&(ratio<=2+1e-8)
        for known in (1.,1.5,2.):
            extra&=~np.isclose(ratio,known,rtol=1e-7)
        if not extra.any():
            raise ValueError("need at least one grid point within [0.5,2] outside 1,1.5,2")
        cols=("distance","crps","brier_extra","decision_loss","extra_distance")
        daily.update({key:np.zeros(len(days)) for key in cols})
        for start in range(12,len(t),192):
            sl=slice(start,start+192)
            pred=c.book[received["state"][sl]]
            actual=y[sl,:,None]>c.levels
            dif=(pred-probs[sl].astype(float))**2
            sq=(pred-actual)**2
            warn=pred[:,:,extra]>=.2
            objective=warn+(10-5*warn)*actual[:,:,extra]
            groups=ix[start-12:start+180]
            for key,row in zip(cols,(dif@c.w,sq@c.w,sq[:,:,extra].mean(2),
                                     objective.mean(2),dif[:,:,extra].mean(2))):
                daily[key]+=np.bincount(groups,weights=row.sum(1),minlength=len(days))
    out={key:float(val.sum()/truth.size) for key,val in daily.items()}
    out.update(n=int(truth.size),days=days.tolist(),budget=c.budget,initial=len(frames[0]),
        bytes=sum(map(len,frames[12:])),frames=len(frames)-12,updates=int(received["updated"][12:].sum()),
        mean_age=float(age.mean()),max_age=int(age.max()),steady_max_age=int(age[24:].max()) if len(age)>24 else None,
        incident=_delays(truth,alarm),sender=_delays(sender,alarm),alarms=alerts,hits=hits,
        precision=100*hits/alerts if alerts else None,recall=100*hits/int(truth.sum()) if truth.any() else None,
        alert_unseen=missed,stale=stale,alert_diff=missed+stale,top_precision=float(100*top.mean()),
        hourly_cost=(alerts+10*int(truth.sum())-5*hits)/12,
        daily={key:val.tolist() for key,val in daily.items()})
    return out

def compare(candidate,reference,draws=5000,seed=4980):
    """Paired circular three-day resampling. Positive values mean lower loss."""
    if candidate["days"]!=reference["days"] or candidate["n"]!=reference["n"]:
        raise ValueError("both methods need the same evaluation panel")
    n=len(candidate["days"])
    rng=np.random.default_rng(seed)
    ix=(rng.integers(0,n,(draws,(n+2)//3))[:,:,None]+np.arange(3)).reshape(draws,-1)[:,:n]%n
    out={}
    for key,values in candidate["daily"].items():
        if key not in reference["daily"]:
            continue
        x=np.array(values)
        base=np.array(reference["daily"][key])
        denom=base[ix].sum(1)
        valid=denom>0
        if not np.any(valid) or base.sum()<=0:
            continue
        paired=100*(1-x[ix].sum(1)[valid]/denom[valid])
        out[key]=[float(100*(1-x.sum()/base.sum())),*np.percentile(paired,[2.5,97.5]).tolist()]
    return out

def run(t,assets,probs,ids,book,levels,y,budget=32,gate=GATE,methods=DEFAULT):
    """Return JSON-serializable reports keyed by method. No fitted state or disk cache."""
    reports={}
    for method in methods:
        c=Codec(assets,book,levels,budget,gate,method)
        frames=transmit(c,t,probs,ids)
        reports[method]=score(c,t,probs,y,decode(c,t,frames),frames)
    return reports
