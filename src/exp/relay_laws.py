"""A check on how much a single location shift misses in conditional message decoding."""
from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from scipy.special import ndtr,ndtri
from engine.codec import assign
from exp.relay_fit import fit,scale,ridge,BASE,Relay,normalize,hour,code,shift,common,lognorm
from exp.relay_data import dataset
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
AXIS=np.array([0,.0001,.0005,.001,.003,.005,.01,.02,.04,.06,.08,.10,.125,.15,.18,.20,.25,.3,.35,.4,
                .45,.50,.55,.60,.65,.70,.75,.8,.85,.90,.95,.975,.99,.995,.999,.9999,1.])
WEIGHT=np.sqrt(np.maximum(1.e-3,AXIS*(1-AXIS)))
def fitmap(h,t,v,cfg,method=0):
    a=normalize(h,t,cfg['individual'])
    x=normalize(common(h),t,cfg['shared'])
    center=-lognorm(v)-np.asarray(cfg['time_shift'])[hour(t),None]
    score=center-a@cfg['local_beta']
    delta=x@cfg['beta']
    u=AXIS[1:-1]
    q=ndtri(u)
    pdf=np.exp(-q*q/2)/np.sqrt(2*np.pi)
    if method==0:
        obs=np.mean(score[:,:,None]>-q,axis=1)
        out=ridge(x,obs,.5)/pdf.clip(.03)
    if method==1:
        std=(np.mean(np.minimum((score-delta[:,None])**2,6.),axis=1)-1)/2
        out=np.array(cfg['beta'])[:,None]-ridge(x,std,.5)[:,None]*q
    if method==2:
        obs=ndtr((score[:,:,None]+1.15*q)/.48).mean(1)
        out=ridge(x,obs,.5)/pdf.clip(.03)
    return out

def func(x,p,beta,tau):
    delta=x@p['beta']
    vals=(1-tau)*delta[:,None]+tau*(x@beta)
    inner=ndtr(ndtri(AXIS[1:-1])+vals)
    table=np.column_stack([np.zeros(len(delta)),inner,np.ones(len(delta))])
    return np.maximum.accumulate(table,axis=1)
def compress(tab,k,seed=520):
    v=(tab-AXIS)*WEIGHT
    centers=MiniBatchKMeans(k,n_init=6,random_state=seed,batch_size=512,max_iter=100).fit(v).cluster_centers_
    for _ in range(10):
        ids=assign(v,centers)
        c=np.bincount(ids,minlength=k)
        tmp=np.zeros_like(centers)
        np.add.at(tmp,ids,v)
        centers=np.where(c[:,None]>0,tmp/c.clip(1)[:,None],centers)
    book=(centers/WEIGHT+AXIS)
    return book[book[:,11].argsort()]

def predict(book,tab,local):
    j=np.searchsorted(AXIS,local,side='right').clip(1,len(AXIS)-1)
    a=(local-AXIS[j-1])/(AXIS[j]-AXIS[j-1])
    if book is None:r=tab
    else:r=book[assign((tab-AXIS)*WEIGHT,(book-AXIS)*WEIGHT)]
    ix=np.arange(len(r))[:,None]
    return r[ix,j-1]*(1-a)+r[ix,j]*a

def scores(label):
    data,tr,ev=dataset(label)
    sender=np.isin(data['assets'],BASE)
    t=data['t'][tr];u=data['t'][ev]
    h=data['h'][:,sender]
    hs=h[tr];z=h[ev];local=data['h'][ev][:,~sender]
    p=data['p'][ev][:,~sender];v=data['r'][tr][:,sender]
    y=data['y'][ev][:,~sender]>1.
    plain=fit(hs,t,v,mode='residual')
    norm=Relay(plain).forecast(z,local,u,p,False)['local']
    loss=lambda a:np.mean(np.square(a.astype('d')-y))
    skill=lambda a:round((1-loss(a)/loss(norm))*100,4)
    out={}
    for pen in [1/3,1.]:
        conf=fit(hs,t,v,alpha=pen,mode='joint')
        raw=Relay(conf).forecast(z,local,u,p,False)
        x=normalize(common(hs),t,conf['shared'])
        w=normalize(common(z),u,conf['shared'])
        out[f"{pen:.2f} location"]=[skill(raw["signal"]),skill(raw["factor"])]
        for method in (0,1,2):
            beta=fitmap(hs,t,v,conf,method)
            for tau in (1/3,2/3,1.):
                table=func(x,conf,beta,tau)
                real=func(w,conf,beta,tau)
                book=compress(table,8)
                fitted=predict(book,real,raw['local'])
                approx=predict(None,real,raw['local'])
                out[f"{pen:.2f} m{method} s{tau:.2f}"]=[skill(fitted),skill(approx)]
    return out
if __name__=='__main__':
    with threadpool_limits(2):
        results=[scores(s) for s in ('A','B','C','D')]
        for k in results[0]:
            arr=np.array([r[k] for r in results])
            print(k,'word',np.round(arr[:,0],2),'avg',np.round(arr.mean(0),3),'lowest',np.round(arr.min(0),3),flush=True)

