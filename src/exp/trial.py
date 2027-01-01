"""Common development screen. Select feature blocks and class of probability reader without December labels."""
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from scipy.special import expit,logit
import lightgbm as lgb
from engine.market import GATE,BASE,CACHE,save
from exp.panel import Panel

GROUPS=dict(dual="dual",har="time dual har",k="time candle",kplus="time candle activity",
            price="time dual har candle",tick="time dual har candle activity",micro="time dual har candle activity intra",all="all")
PARAMS=dict(num_threads=3,num_leaves=16,max_depth=6,lambda_l2=7.,min_data_in_leaf=200,objective="binary",
            learning_rate=.06,verbosity=-1,max_bin=100,deterministic=True,force_col_wise=True,
            feature_fraction=.75,bagging_freq=2,bagging_fraction=.85,seed=131)
def train(x,y,steps=105,weight=None,**params):
    return lgb.train(PARAMS|params,lgb.Dataset(np.ascontiguousarray(x),label=y,weight=weight,free_raw_data=True),num_boost_round=steps)

def score(v,y,width,core):
    v=np.asarray(v)
    y=np.asarray(y,float)
    b=np.square(y-v)
    t=v.reshape(-1,width)
    def top(i,k):
        a=t[:,i]
        u=np.take_along_axis(y.reshape(t.shape)[:,i],np.argsort(-a,axis=1,kind='stable')[:,:k],axis=1)
        return int(u.sum())
    idx=np.asarray(core).reshape(t.shape)[0]
    d=dict(brier=float(b.mean()),log=float(-(y*np.log(v.clip(1e-7))+(1-y)*np.log((1-v).clip(1e-7))).mean()),
           avg=float(v.mean()),f10=int((v>=.1).sum()+10*y[v<.1].sum()),f20=int((v>=.2).sum()+5*y[v<.2].sum()+5*y.sum()),
           ncrit=int(y[v<.025].sum()),t2=top(idx,2),t8=top(slice(None),int(round(width*.125))),
           orig=float(b[core].mean()) if np.any(core) else 0)
    return d

def brief(n,d):
    print(f"{n:<20s} {d['brier']:.6f} {d['log']:.6f} p={d['avg']:.4f} cost={d['f10']}/{d['f20']} "
          f"tail={d['ncrit']:3d} top={d['t2']}/{d['t8']} core={d['orig']:.6f}",flush=True)

def run():
    p=Panel()
    print('samples',p.X.shape, 'raw events',p.event.sum(),flush=True)
    w,r,d=p.fold()
    tr=p.between("2026-09-01","2026-11-05")
    print('dev',p.event[d].sum(),p.event[d].mean(),p.event[d&p.core].mean(), 'train',p.event[tr].mean(),flush=True)
    arr={}
    for name,which in GROUPS.items():
        j=p.cols(which)
        kw={'num_leaves':5,'min_data_in_leaf':500} if name=='dual' else {}
        x=p.X[:,j]
        net=train(x[tr],p.event[tr],**kw)
        v=net.predict(x[d])
        arr[name]=v
        brief(name,score(v,p.event[d],p.a,p.core[d]))
        if name in ['all','micro']:
            it=net.feature_importance(importance_type="gain")
            print(' '.join([f"{p.names[j[a]]} {it[a]/it.sum():.1%}" for a in np.argsort(-it)[:14]]),flush=True)
    brief('raw-order',score(p.s[d]/(p.s[d]+GATE),p.event[d],p.a,p.core[d]))
    save(CACHE/'fields/screen.npz',**arr)

if __name__=="__main__":run()
