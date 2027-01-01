"""Fit a small correction vocabulary after training the continuous forecaster."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import json
from engine.market import ROOT,utc,GATE,CACHE
from engine.revision import KNOTS,METRIC,features,message
from engine.codec import forecast,assign
from engine.runtime import Engine
from exp.pit_source import probability
from exp.rank_words import split_tree,ranks,decode,kmeans
from exp.panel import Panel
SEEDS=(4,18,26,51,975,923)

def train(h,names,y,v,tree,read,mode='delta:2',nwords=8):
    train_data=dict(x=h[tree],rank=v[tree],p=h[tree,-1].astype('d'),y=y[tree])
    calib=ranks(v[read])
    out=[]
    for seed in SEEDS:
        learn=split_tree(train_data,mode,16,seed)
        t=learn.tree_
        codes=learn.apply(h[read])
        table=decode(calib,codes,180.)
        if len(table)<t.node_count:
            table=np.vstack([table,np.tile(KNOTS,(t.node_count-len(table),1))])
        out.append(dict(left=t.children_left,right=t.children_right,cut=t.threshold,
                     feature=t.feature,maps=table))
    raw=message(h[read],out)
    q=(raw-KNOTS)*METRIC
    centers,idx,_=kmeans(q,q,nwords)
    mat=centers/METRIC+KNOTS
    mat[:,0]=0.
    mat[:,-1]=1.
    mat=np.maximum.accumulate(mat.clip(0,1),axis=1)
    mat=mat[np.argsort(mat[:,13])]
    ids=assign(q,(mat-KNOTS)*METRIC)
    return dict(meta=dict(columns=names,mode=mode,counts=np.bincount(ids,minlength=len(mat)).tolist(),
                split=int(tree.sum()),read=int(read.sum()),seeds=SEEDS),
                trees=[{k:v.tolist() for k,v in t.items()} for t in out],table=mat.tolist())

def fit(engine,x,y,t,start,end,mode='delta:2',nwords=8):
    mid=start+15*86400
    a=(t>=start)&(t+3900<=mid)
    b=(t>=mid)&(t+3900<=end)
    u=a|b
    x=x[u]
    z=np.concatenate([forecast(engine.models['trade'],r,engine.names) for r in np.array_split(x,5)],axis=1)
    v=probability(z,y[u])
    h,names=features(x,engine.names,z)
    result=train(h,names,y[u]/GATE,v,a[u],b[u],mode,nwords)
    result['meta'].update(period=[int(start),int(mid),int(end)],teacher=engine.parameters)
    return result

def fit_period(p,engine,begin,end,path,mode='delta:2',nwords=8):
    a=p.between(begin,end)
    model=fit(engine,p.X[a],p.Y[a,0],p.time[a],utc(begin),utc(end),mode,nwords)
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(model,separators=(',',':')))
    print(path,model["meta"]["counts"],np.round(np.array(model["table"])[:,13],3),flush=True)

if __name__=='__main__':
    data=Panel(CACHE/'fields'/'dense.npz')
    fit_period(data,Engine(),'2026-11-01','2026-12-01',ROOT/'src/revisions/r8.json')

