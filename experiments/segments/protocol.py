"""The registered 128-bit observations. Runtime requires only NumPy."""
from __future__ import annotations
from datetime import datetime,timezone
from pathlib import Path
from hashlib import sha256
import json
import os
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HOME=Path(os.environ.get('QL_DATA',Path.home()/'.cache/quantllm'))
CACHE=HOME/'field'
BASE='ADA ASTR ATOM BTC CHR DOT ETC ETH GLM KAVA NEAR ONE STX SUI UNI XLM'.split()
NEW='INJ IOST IOTA JASMY LDO LPT MAGIC MANA OP PORTAL ROSE RSR SKL SNX THETA XTZ'.split()
GATE=8.754667034436032
CAPACITIES=(7,15)
METHODS=('clock','variance','recent','micro','timing_variance','lag_variance')
LAMPS=('clock','recent','micro','low')
RULES=('variance',)
FRAME=80
MINIMUM=4
MAXIMUM=35
PRIOR=20
HISTORY=240


def utc(text):
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp())


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def units(asset):
    with np.load(CACHE/'slices'/(asset+'.npz')) as f:
        return np.asarray(json.loads(str(f['description']))['scale'],dtype=float)


def cumulative(v):
    return np.r_[0.,np.cumsum(v,dtype=float)]


def measures(cells,unit):
    """Columns are close, trade count, quote volume, signed quote volume."""
    r=np.diff(np.log(cells[:,0]),prepend=np.log(cells[0,0]))*1e4/unit[0]
    v=r*r
    return dict(v=cumulative(v),r=cumulative(r),n=cumulative(cells[:,1]/unit[2]),
                q=cumulative(cells[:,2]),f=cumulative(cells[:,3]),
                position=cumulative(v*(np.arange(len(v))%FRAME+1)))


def targets(x,idx):
    """Historical outcome calculation, kept separate from the feature map."""
    v=x['v']
    return np.sqrt(np.maximum(0,v[idx+260]-v[idx+20]))/GATE


def boundaries(x,kind):
    """Frame-relative stop times and reason codes. The first threshold crossing
    determines a raw stopping time. Clip to the ex ante feasible interval.

    Computing a vector of all possible prefixes is equivalent to scanning until
    the first crossing. The current segment never uses any later crossing.
    """
    starts=np.arange(0,len(x['v'])-1,FRAME)
    ends=np.empty((len(starts),4),dtype=np.int16)
    why=np.zeros_like(ends,dtype='u1')
    if kind in LAMPS:
        ends[:]=[32,56,72,80] if kind=='recent' else [20,40,60,80]
        return ends,why
    if kind not in RULES:
        raise ValueError(kind)
    elapsed=np.zeros(len(starts),int)
    steps=np.arange(1,MAXIMUM+1)
    for j in range(3):
        remain=FRAME-elapsed
        target=remain/(4-j)
        lo=np.maximum(MINIMUM,remain-MAXIMUM*(3-j))
        hi=np.minimum(MAXIMUM,remain-MINIMUM*(3-j))
        left=starts+elapsed
        accumulator=x['n' if kind=='trades' else 'v']
        before=np.maximum(0,left-HISTORY)
        prior=(accumulator[left]-accumulator[before]+1.)/(left-before+PRIOR)
        index=left[:,None]+np.minimum(steps[None,:],hi[:,None])
        if kind=='excursion':
            amount=(x['r'][index]-x['r'][left,None])**2
        else:
            amount=accumulator[index]-accumulator[left,None]
        crossed=amount>=(target*prior)[:,None]
        first=np.where(crossed.any(1),crossed.argmax(1)+1,MAXIMUM+1)
        length=np.clip(first,lo,hi)
        why[:,j]=np.where(first<lo,1,np.where(first>hi,2,0))
        elapsed+=length
        ends[:,j]=elapsed
    ends[:,3]=FRAME
    why[:,3]=3
    return ends,why


def observed(x,start,end):
    """Measurements on [start,end), including zero volume and zero length."""
    diff=lambda k:x[k][end]-x[k][start]
    vol=np.sqrt(np.maximum(0.,diff('v')))
    body=diff('r')
    number=np.maximum(0.,diff('n'))
    cash=diff('q')
    pressure=np.divide(diff('f'),cash,out=np.zeros_like(cash),where=cash>0)
    return vol,body,number,pressure


def pack(vals,width=8):
    """4 signed/unsigned channels. At width=7 allocate 7+7+7+6 bits."""
    vol,body,n,pressure=vals
    a=(1<<width)-1
    b=a//2
    c=b if width==8 else (1<<(width-2))-1
    unsigned=lambda z:np.maximum(np.rint(a*z.clip(0.,1.)),z>0).astype('u4')
    signed=lambda z,m:(np.rint(m*z.clip(-1.,1.))+m).astype('u4')
    v=unsigned(np.arcsinh(vol*4)/np.arcsinh(256.))
    r=signed(np.arcsinh(body*4)/np.arcsinh(256.),b)
    count=unsigned(np.log1p(n*16)/np.log1p(65536.))
    f=signed(pressure,c)
    return v|(r<<width)|(count<<(2*width))|(f<<(3*width))


def unpack(z,width=8):
    a=(1<<width)-1
    b=a//2
    c=b if width==8 else (1<<(width-2))-1
    v=(z&a)/a
    r=((z>>width)&a)/b-1.
    count=((z>>(2*width))&a)/a
    flow=((z>>(3*width))&(2*c+1))/c-1.
    return np.stack([np.sinh(v*np.arcsinh(256.))/4,np.sinh(r*np.arcsinh(256.))/4,
                     np.expm1(count*np.log1p(65536.))/16,flow],axis=-1)


def compress(x,ends,kind):
    starts=np.arange(len(ends))[:,None]*FRAME
    lens=np.diff(ends,axis=1,prepend=0)
    end=starts+ends
    start=end-lens
    vals=observed(x,start,end)
    z=pack(vals)
    if kind in ('clock','recent'):
        return z
    payload=pack(tuple(v[:,:3] for v in vals),7)
    if kind=='micro':
        # Five-bit causal within-packet center of variance, or 0 when flat.
        mass=vals[0]**2
        moment=x['position'][end]-x['position'][start]
        center=np.divide(moment,mass,out=np.zeros_like(moment),where=mass>0)-(start-starts)
        side=np.where(mass>0,np.rint(center).clip(1,20),0)[:,:3]
    elif kind=='low':
        side=np.zeros_like(payload)
    else:
        side=lens[:,:3]-MINIMUM
        assert side.min()>=0 and side.max()<32
    z[:,:3]=payload|(side.astype('u4')<<27)
    return z


def decode(z,kind):
    """Causal decoder for the complete stream. Length of slot 4 is implicit.
    When scoring within a frame only consume the packets whose end has passed.
    """
    vals=unpack(z)
    side=np.zeros_like(z,dtype=float)
    if kind not in ('clock','recent'):
        vals[:,:3]=unpack(z[:,:3],7)
        side[:,:3]=z[:,:3]>>27
    lens=np.full(z.shape,20,int)
    if kind=='recent':
        lens[:]=[32,24,16,8]
    elif kind not in LAMPS:
        d=side[:,:3].astype(int)+MINIMUM
        lens[:,:3]=d
        lens[:,3]=FRAME-d.sum(axis=1)
        side=lens/20.
    if kind=='micro':
        side/=20.
    return vals,lens,side


def encode(x,unit):
    out={'unit':unit}
    for kind in (*LAMPS,'variance'):
        ends,_=boundaries(x,kind)
        out[kind]=compress(x,ends,kind)
    # The first day cannot support yesterday's schedule. The registered
    # contrast drops all timestamps with any such frame in memory.
    lag=ends.copy()
    lag[72:]=ends[:-72]
    lag[:72]=[20,40,60,80]
    out['lag_variance']=compress(x,lag,'lag_variance')
    return out


def features(z,kind,f,t):
    """Feature extraction at closed frame f. No target argument."""
    if kind=='timing_variance':
        vals,lens,_=decode(z['low'],'low')
        _,_,side=decode(z['variance'],'variance')
    else:
        vals,lens,side=decode(z[kind],kind)
    offset=np.full(len(t),80)
    arrived=np.full(len(t),4)
    age=np.zeros(len(t))
    right=4*(f+1)
    v,r,n,flow=vals.reshape(-1,4).T
    duration=lens.ravel()/20
    info=side.ravel()
    volrate=v/np.sqrt(duration)
    count=n/duration
    snapshots=np.column_stack((volrate,r/np.sqrt(duration),count,flow,duration,info))
    observations=[]
    day=t%86400*2*np.pi/86400
    dow=(t//86400+3)%7
    unit=z['unit']
    observations.extend((np.sin(day),np.cos(day),np.sin(2*day),np.cos(2*day),dow>=5,dow==0,
                         np.full(len(t),np.log(unit[0])),np.full(len(t),np.log(unit[2])),
                         offset,age,arrived))
    # Preserve order within the last four closed segments.
    for lag in range(1,5):
        observations.extend(snapshots[right-lag].T)
    # Shared summaries. At a frame end these are 20m,1h,6h,24h exactly.
    v2=v*v
    agg=np.column_stack([v2,r,n,flow*n,abs(flow)*n,duration,(n>0)*duration,
                         v*np.sqrt(duration),v2*v2,abs(r),info,info*info,n*n])
    cs=np.vstack([np.zeros((1,agg.shape[1])),agg.cumsum(axis=0)])
    scales=[]
    for width in (1,3,18,72):
        left=4*(f+1-width)
        total=cs[right]-cs[left]
        energy,body,trades,signed,absflow,span,act,path,concentration,steps,s1,s2,n2=total.T
        mass=np.maximum(span,.05)
        sample_size=np.maximum(1,right-left)
        rv=np.sqrt(np.clip(12*energy/mass,0,None))
        scales.append((rv,trades/mass))
        observations.extend((rv,body/np.sqrt(mass),trades/mass,signed/np.maximum(trades,.001),
                             absflow/np.maximum(trades,.001),act/mass,path/mass,steps/mass,
                             concentration/np.maximum(energy*energy,.0001),n2/np.maximum(trades*trades,.0001),
                             s1/sample_size,s2/sample_size))
    for low,high in ((0,1),(1,2),(1,3),(2,3)):
        for v1,v2 in zip(scales[low],scales[high]):
            observations.append((v1+.05)/(v2+.05))
    return np.column_stack(observations).astype("f")


def predict(model,x):
    """Evaluate a fixed ensemble of numeric-split trees without LightGBM."""
    variable,bound,left,right=model
    rows=np.arange(len(x))
    score=np.zeros(len(x))
    for field,threshold,low,high in zip(variable,bound,left,right):
        node=np.zeros(len(x),int)
        for _ in range(len(field)):
            j=field[node]
            stay=j<0
            if stay.all():
                break
            child=np.where(x[rows,j]<=threshold[node],low[node],high[node])
            node=np.where(stay,node,child)
        score+=threshold[node]
    return 1./(1.+np.exp(-score))


def weights(folder=ROOT):
    with np.load(folder/'weights.npz',allow_pickle=False) as z:
        return {key:(z[key+'_v'],z[key+'_b'],z[key+'_l'],z[key+'_r'])
                for key in (f'{m}_{leaves}' for m in METHODS for leaves in CAPACITIES)}
