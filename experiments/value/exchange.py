"""Capped participation replay against 15-second realized sell flow, no order book."""
from dispatch import ARMS,SIZE,CACHE,PIECES,np,schedule,riskbook
from dataclasses import dataclass
from pathlib import Path

# At each block's close the resulting flow is known; it is never used for scheduling.
PART=(.01,.05,None)
FEE_BP=5.
SLICES=np.arange(1,241).reshape(12,20)/4+5
SCHEDULES=("main","fee0","fee10","low","high","cap5","uncapped","residual100","pending_mark","pending_zero")


def market_file(kind,asset,month,what):
    folder="detailed" if kind=="client" else kind
    return CACHE/folder/what/f"{asset}-{month}.npz"


@dataclass
class PathData:
    price:np.ndarray
    end:np.ndarray
    low:np.ndarray
    high:np.ndarray
    close:np.ndarray
    selling:np.ndarray
    volatility:np.ndarray
    available:np.ndarray
    buffer:np.ndarray


def tape(kind,sym,m,t):
    """All prices are relative to the last print at issue. g[:,0] is a 15s slot number."""
    with np.load(market_file(kind,sym,m,"cells")) as z:
        g=z["g"]
    if np.any(np.diff(g[:,0])!=1) or len(g)%20:
        raise ValueError("broken 15-second clock")
    with np.load(market_file(kind,sym,m,"blocks")) as z:
        b=z["b"]
    start=int(g[0,0])*15
    at=(np.asarray(t)-start)//15
    prior=np.where(at>0,g[at-1,4],g[19,4]*np.exp(-b[0,0]/1e4))
    begin=at+20
    idx=begin[:,None]+np.arange(240)
    valid=idx<len(g)
    sel=idx.clip(max=len(g)-1)
    ratio=lambda col:(g[sel,col]/prior[:,None]).reshape(-1,12,20)
    low,high,close=[ratio(col) for col in (3,2,4)]
    cash=np.where(valid,np.maximum((g[sel,6]-g[sel,7])*.5,0.),0.)
    # Tiny negative roundoff in source sums represents zero flow.
    cash[cash<1.e-7]=0.
    buffer=g[(begin-1).clip(max=len(g)-1),4]/prior
    rv=np.linalg.norm(np.diff(np.log(np.column_stack([buffer,close.reshape(len(t),240)])),axis=1),
                      axis=1)*1.e4
    return PathData(prior,close[:,-1,-1],low,high,close,cash.reshape(-1,12,20),rv,
                    valid.sum(1),buffer)


def volume(d,part):
    # Sell notional / maximum quote is a lower bound on historical sell units.
    if part is None:
        return (d.selling>0).astype("d")
    return part*d.selling/(d.high*SIZE)


def fill(d,part,label):
    """One fixed ticket per five minutes. Unfilled amounts stay in inventory."""
    cap=volume(d,part)
    limit=PIECES[int(label)][None,:,None]
    cum=np.minimum(np.cumsum(cap,axis=2),limit)
    return np.diff(cum,prepend=0.,axis=2)


def outcomes(d):
    """Evaluate only 3 fixed profiles once, independent of the signals."""
    out={}
    amt=lambda x:x.sum(axis=(1,2))
    for kind,pct in zip(("main","wide","free"),PART):
        xs=[fill(d,pct,k) for k in range(3)]
        def stack(f):
            return np.stack([f(x) for x in xs],axis=1)
        out[kind+"_size"]=stack(amt)
        out[kind+"_cash"]=stack(lambda x:amt(x*d.close))
        out[kind+"_age"]=stack(lambda x:65.-amt(x*(65.-SLICES)))
        if kind=="main":
            out["low"]=stack(lambda x:amt(x*d.low))
            out["high"]=stack(lambda x:amt(x*d.high))
            out["slices"]=stack(lambda x:(x.sum(2)>0).sum(1))
    return out


def month_data(kind,m):
    src=riskbook(kind,m)
    t,s,vis=src["t"],src["assets"],src["visible"]
    action,rank=schedule(s,src["scores"],vis)
    # Selection has finished; only now build the cash-flow paths.
    i,j=np.nonzero(vis)
    rows=dict(t=t[i],symbol=j.astype("i2"),complete=src["complete"][vis],
              action=action[vis],rank=rank[vis],scores=src["scores"][vis],gate=src["cap"][j])
    for k,asset in enumerate(s):
        ids=np.flatnonzero(j==k)
        if not len(ids):
            continue
        d=tape(kind,asset,m,t[i[ids]])
        if not np.array_equal(d.available==240,rows["complete"][ids]):
            raise ValueError("precomputed data and execution tape misaligned")
        arrays=dict(outcomes(d),end=d.end,price=d.price,rv=d.volatility,buffer=d.buffer)
        for key,a in arrays.items():
            if key not in rows:
                rows[key]=np.empty((len(i),*a.shape[1:]),dtype="d")
            rows[key][ids]=a
    return rows


def settle(rows,j,mode="main"):
    """A mark on carry is explicitly separate from cash. Losses in decision-price bp."""
    level=rows["action"][:,j]
    profile={"cap5":"wide","uncapped":"free"}.get(mode,"main")
    action=(np.arange(len(level)),level)
    take=lambda name:rows[name][action]
    qty=take(profile+"_size").clip(0,1)
    gross=take(mode if mode in ("low","high") else profile+"_cash")
    fee=gross*{"fee0":0.,"fee10":10.}.get(mode,FEE_BP)*1.e-4
    residual=(1.-qty)*rows["end"]
    if mode=="residual100":
        residual*=.99
    if mode=="pending_zero":
        residual[~rows["complete"]]=0.
    net=gross-fee
    value=net+residual
    return dict(loss=(1.-value)*1.e4,net=net,qty=qty,gross=gross,fee=fee,mark=residual,
                age=take(profile+"_age"),done=qty>1.-1.e-10)
