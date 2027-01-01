"""Fit the shared state only on the sender markets. All labels precede deployment."""
from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import json
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from engine.market import ROOT,BASE,CACHE,GATE,utc
from engine.common_word import PROB,WEIGHT,curves,assign,CommonWord
from engine.relay import signals,normalize,common,lognorm,hour,code,FULL
from engine.runtime import Engine
from engine.law import survival
from engine.codec import forecast
from exp.relay_fit import fit,ridge,group,quantize

def compress(rows,k,seed=520):
    x=(rows-PROB)*WEIGHT
    centers=MiniBatchKMeans(k,n_init=6,random_state=seed,batch_size=512,max_iter=100).fit(x).cluster_centers_
    for _ in range(10):
        j=assign(rows,centers/WEIGHT+PROB)
        c=np.bincount(j,minlength=k)
        acc=np.zeros_like(centers)
        np.add.at(acc,j,x)
        centers=np.where(c[:,None]>0,acc/c.clip(1)[:,None],centers)
    book=centers/WEIGHT+PROB
    return np.maximum.accumulate(book[book[:,11].argsort()].clip(0,1),axis=1)

def learn(h,t,v):
    a=1.
    cfg=fit(h,t,v,alpha=a,mode='joint',detail=False)
    local=normalize(h,t,cfg['individual'])
    x=normalize(common(h),t,cfg['shared'])
    baseline=-lognorm(v)-np.asarray(cfg['time_shift'])[hour(t),None]
    score=baseline-local@cfg['local_beta']
    mu=x@cfg['beta']
    scale=(np.mean(np.minimum((score-mu[:,None])**2,6.),axis=1)-1.)/2
    cfg.update(scale_beta=ridge(x,scale,.5).tolist(),scale_weight=1./3)
    tab=curves(x,cfg)
    matrix=compress(tab,cfg['k'])
    ids=assign(tab,matrix)
    clock=group(matrix[ids],hour(t),prior=5.)
    ref=lambda k:ridge(local.reshape(-1,15),baseline.ravel(),k)
    params=dict(semantics='shared hour-ahead residual distributions',senders=BASE,
                start=int(t.min()),cutoff=int(t.max()),observations=int(len(t)),
                table=matrix.tolist(),counts=np.bincount(ids,minlength=cfg['k']).tolist(),
                refit=ref(1/3).tolist(),refit_equal=ref(a).tolist(),
                clock_table=clock.tolist(),others={})
    cfg.update(params)
    ablations={'scalar':FULL,'level':[2,5,8,11,14],'direction':[j for j in FULL if j%3!=2],
              'common_hour':[7],'declines':[6],'quick':[6,7,8],'scrambled':FULL}
    for key,cols in ablations.items():
        # A one-week lag is used only as a negative control on the calibration set.
        target=np.roll(v,7*72,axis=0) if key=='scrambled' else v
        control=fit(h,t,target,alpha=a,mode='joint',cols=cols,detail=False)
        own=cfg['local_beta'] if key=='scrambled' else control['local_beta']
        cfg["others"][key]=dict(beta=control['beta'],centers=control['centers'],local=own)
    return cfg

def train_from_x(engine,x,y,t,assets):
    cols=[list(assets).index(a) for a in BASE]
    x=x[:,cols]
    h=signals(x,engine.names)
    z=forecast(engine.models['trade'],x.reshape(-1,x.shape[-1]),engine.names)
    v=survival(z,np.log(np.maximum(y[:,cols].ravel(),1e-8))).mean(0).reshape(len(t),len(cols))
    cfg=learn(h,t,v)
    cfg['teacher']=engine.parameters
    return cfg

def rolling(period,path):
    from exp.window import PATH,date
    from exp.panel import Panel
    if period=='blind':
        p=Panel(CACHE/'fields/dense.npz');start=utc("2026-11-01");end=utc("2026-12-01")
        model=Engine()
    else:
        p=Panel(PATH/period/'train.npz');start=date(period,-1);end=date(period)
        model=Engine(PATH/period/'models')
    mask=(p.time>=start)&(p.time+3900<=end)
    x=p.X[mask].reshape(-1,p.a,p.X.shape[-1])
    y=p.Y[mask,0].reshape(-1,p.a)
    t=p.time[mask][::p.a]
    result=train_from_x(model,x,y,t,p.symbols)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,separators=(',',':')))
    print(period,result['counts'],np.round(np.array(result['table'])[:,11],3),flush=True)

def benchmark():
    from exp.relay_data import dataset
    for part in ('A','B','C','D'):
        data,tr,ev=dataset(part)
        sender=np.isin(data['assets'],BASE)
        h=data['h'][:,sender]
        cfg=learn(h[tr],data['t'][tr],data['r'][tr][:,sender])
        s=CommonWord(cfg)
        p=data['p'][ev][:,~sender]
        y=data['y'][ev][:,~sender]>1.
        out=s.evaluate(h[ev],data['h'][ev][:,~sender],data['t'][ev],p)
        loss=lambda a:np.square(a.astype('d')-y).mean()
        L=loss(out['independent'])
        summary={k:round((1-loss(v)/L)*100,3) for k,v in out.items() if k!='message'}
        print(part,summary,flush=True)

if __name__=='__main__':
    from exp.window import PERIODS,PATH
    with threadpool_limits(2):
        if 'develop' in sys.argv:benchmark()
        else:
            for m in (sys.argv[1:] or ['blind',*PERIODS]):
                rolling(m,ROOT/'src/relay/market.json' if m=='blind' else PATH/m/'market.json')

