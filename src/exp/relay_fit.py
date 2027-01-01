"""Learn shared innovations from a calibration month that ended before evaluation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import json
import numpy as np
from engine.relay import CLIENTS,BASE,NAMES,FULL,common,normalize,hour,code,lognorm,shift,Relay
from engine.market import GATE,CACHE,save

def ridge(x,y,alpha):
    x=x-x.mean(0)
    return np.linalg.solve(x.T@x+len(x)*alpha*np.eye(x.shape[1]),x.T@(y-y.mean(0)))

def group(mean,tau,m=24,prior=10.):
    center=np.asarray(mean.mean(0))
    acc=np.zeros((m,)+center.shape)
    np.add.at(acc,tau,mean)
    count=np.bincount(tau,minlength=m).reshape((m,)+(1,)*center.ndim)
    return (acc+prior*center)/(count+prior)

def scale(h,t):
    x=h.reshape(-1,h.shape[-1])
    ta=np.broadcast_to(t[:,None],(len(t),len(x)//len(t))).ravel()
    center=x.mean(0)
    sd=x.std(0).clip(1e-5)
    z=((x-center)/sd).clip(-3,3)
    clock=group(z,hour(ta),prior=16.)
    off=(z-clock[hour(ta)]).mean(0)
    spec=dict(center=center.tolist(),sd=sd.tolist(),clock=clock.tolist(),offset=off.tolist())
    return normalize(h,t,spec),spec

def quantize(x,k):
    bins=np.quantile(x,(np.arange(k)+.5)/k)
    for _ in range(100):
        labels=code(x,bins)
        count=np.bincount(labels,minlength=k)
        mid=np.bincount(labels,x,minlength=k)/count.clip(1)
        mid[count==0]=bins[count==0]
        if np.max(abs(mid-bins))<1.e-7:break
        bins=mid
    return bins

def fit(h,t,v,alpha=1./3,local_penalty=1./3,mode='residual',k=8,cols=None,detail=True):
    """h[t,a,:] from each sender. v[t,a] is its realized survival rank from a frozen model."""
    n,m=h.shape[:2]
    assert v.shape==(n,m)
    e=-lognorm(v)
    z0=e.mean(1)
    mu=group(z0,hour(t),prior=12.)
    mu-=mu.mean()
    x,ind=scale(h,t)
    ctx,shared=scale(common(h),t)
    err=e-mu[hour(t),None]
    loc=ridge(x.reshape(n*m,-1),err.ravel(),local_penalty)
    eq=err-(x@loc)
    def regress(allowed,objective,coefficient):
        b=np.zeros(len(NAMES))
        b[allowed]=ridge(ctx[:,allowed],objective,coefficient)
        return b
    if cols is None:cols=FULL
    if mode=='joint':
        mat=np.concatenate([x,np.repeat(ctx[:,None,cols],m,axis=1)],axis=2)
        theta=ridge(mat.reshape(n*m,-1),err.ravel(),alpha)
        loc=theta[:x.shape[2]]
        beta=np.zeros(len(NAMES))
        beta[cols]=theta[x.shape[2]:]
    elif mode=='raw':
        beta=regress(cols,err.mean(1),alpha)
    else:
        beta=regress(cols,eq.mean(1),alpha)
    z=ctx@beta
    centers=quantize(z,k)
    ids=code(z,centers)
    variants=dict(common_hour=[7],declines=[6],peer_vol=[2,5,8,11,14],
            hour_state=[6,7,8],directions=[j for j in FULL if j%3!=2],breadth=[0,3,6,9,12],
            short_context=[3,4,5,6,7,8,9,10,11])
    alternatives={}
    if detail:
        for key,j in variants.items():
            alternatives[key]=regress(j,eq.mean(1),alpha).tolist()
    return dict(mode=mode,alpha=alpha,local_penalty=local_penalty,cols=list(cols),k=k,inputs=NAMES,
                individual=ind,shared=shared,time_shift=mu.tolist(),local_beta=loc.tolist(),beta=beta.tolist(),
                centers=centers.tolist(),counts=np.bincount(ids,minlength=k).tolist(),ablations=alternatives)

def screen():
    from exp.relay_data import dataset
    allrows=[]
    for k in ('A','B','C','D'):
        data,tr,ev=dataset(k)
        recipient=~np.isin(data['assets'],BASE)
        assert recipient.sum()==47
        h=data['h'][:,~recipient]
        hs=h[tr];v=data['r'][tr][:,~recipient]
        ht=data['h'][ev][:,recipient];t=data['t']
        p=data['p'][ev][:,recipient]
        event=data['y'][ev][:,recipient]>1
        def loss(q):return float(np.square(q.astype('d')-event).mean())
        def skill(q,r):return round(100*(1-loss(q)/loss(r)),3)
        for mode in ('raw','residual','joint'):
            for alpha in (.08,1./3,1.,4.):
                cfg=fit(hs,t[tr],v,alpha=alpha,mode=mode)
                reader=Relay(cfg)
                a=reader.forecast(h[ev],ht,t[ev],p)
                null=a['local']
                u=a['signal']
                print(k,mode,f"{alpha:.2f}",f"local {loss(null):.7f}",'word/cont/v/ret',*[skill(a[s],null) for s in
                  ('signal','factor','peer_vol','common_hour')],'word/raw',skill(u,p),
                  'word/min',round(min(loss(null)-loss(u),loss(a['factor'])-loss(u)),6),flush=True)
                allrows.append(dict(fold=k,mode=mode,alpha=alpha,local=loss(null),base=loss(p),
                        **{key:loss(a[key]) for key in ['signal','factor',*cfg['ablations']]}))
    (CACHE/'rank'/'choices.json').write_text(json.dumps(allrows,indent=2))
if __name__=='__main__':screen()

