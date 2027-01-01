"""Conditional calibration as a source of predictive vocabulary.

Targets are ranks within the unbinned forecast, not future volatility levels.
One model generates the ranks, a second interval learns the partition, the next
interval determines how much each word changes predictions.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from exp.pit_source import HERE,DATA,probability
from engine.market import GATE,utc,BASE
from engine.codec import GRID,AT,twcrps,predicted_cdf
from engine.law import channels
from exp.panel import Panel

def indicators(v):
    a=[.01,.025,.05,.1,.15,.25,.4,.5,.6,.75,.9,.975]
    return ((v[:,None]<a)-np.array(a)) / (np.array(a)*(1-np.array(a)))**.25

def cal(y,x):
    v=np.sort(y)
    return np.searchsorted(v,x,'left')/len(v) if len(v) else x

def inputs(X,names,z,q):
    a,s,headers=channels(X,names,'latent')
    b,s,labels=channels(X,names,'stable')
    add=[j for j,key in enumerate(labels) if key not in headers]
    k=z.mean(0)
    moments=np.column_stack([k[:,0],k[:,1],k[:,2]-k[:,0],k[:,3],k[:,4],z[:,:,0].std(0),q])
    x=np.column_stack([a,b[:,add],moments])
    return x,headers+[labels[j] for j in add]+['mu','sigma','diff','tail','mix','dispersion','gate']

def summarize(tag,fit,x,d):
    q=fit
    a=d['y']>1.
    core=d['core']
    s=(q-a)**2
    w=(d['base']-a)**2
    gain=(w-s)/w.mean()*100
    print(f"{tag:<21} {s.mean():.7f} {gain.mean():+.3f}% core={gain[core].mean():+.3f}% "
          f"event={gain[a].sum()/len(a):+.3f} quiet={gain[~a].sum()/len(a):+.3f} "
          f"bias={100*(q-a.astype(float)).mean():+.3f}",flush=True)

def prepare():
    p=Panel(DATA)
    with np.load(HERE/'dev.npz') as z:
        v=z['exceed'];i=z['idx'];n=z['z'].astype(float)
    q=probability(n,GATE)
    x,names=inputs(p.X[i],p.names,n,q)
    t=p.time[i]
    tr=t+3900<=utc("2026-10-16")
    ca=(t>=utc("2026-10-16"))&(t+3900<=utc("2026-11-01"))
    ev=(t>=utc("2026-11-01"))&(t%3600==0)
    y=p.Y[i,0]/GATE
    d=dict(x=x,names=names,z=n,p=q,t=t,core=p.core[i],y=y,rank=v)
    print("partition,calibration,evaluation",tr.sum(),ca.sum(),ev.sum(),len(names),flush=True)
    def subset(sel):
        return dict(x=x[sel],names=names,z=n[:,sel,:],p=q[sel],t=t[sel],core=p.core[i[sel]],y=y[sel],
                    rank=v[sel],base=q[sel])
    return subset(tr),subset(ca),subset(ev)

def tree(tr,ca,ev,mode,leaves,seed):
    x=tr['x'];v=tr['rank']
    if mode=='rank':lab=indicators(v)
    if mode=='score':lab=((tr['y']>1.)-tr['p'])
    if mode=='delta':lab=np.column_stack([indicators(v),((tr['y']>1.)-tr['p'])*2])
    if mode=='levels':lab=(tr['y'][:,None]>np.array([.35,.5,.7,.8,1.,1.5,2.])).astype(float)
    if mode=='anchor':
        x=x[:,-7:]
        lab=indicators(v)
    if mode=='shape':lab=((x-x.mean(0))/x.std(0).clip(.01)).clip(-4,4)
    obj=DecisionTreeRegressor(max_leaf_nodes=leaves,max_features=.45,max_depth=9,random_state=seed,
                              min_samples_leaf=400).fit(x,lab)
    j=obj.apply(ca['x'][:,-x.shape[1]:]);k=obj.apply(ev['x'][:,-x.shape[1]:])
    out=np.empty_like(ev['p'])
    for a in np.unique(k):
        ix=k==a
        out[ix]=cal(ca['rank'][j==a],ev['p'][ix])
    return out

def centered():
    tr,ca,ev=prepare()
    raw=ev['p']
    summarize("net",raw,None,ev)
    adj=ev.copy()
    ref=np.sort(ca['rank'])
    adj['p']=np.interp(raw,np.arange(1,len(ref)+1)/len(ref),ref)
    glob=cal(ca["rank"],raw)
    for mode in ('rank','delta','score','anchor','levels','shape'):
        for n in (16,64):
            post=np.mean([tree(tr,ca,adj,mode,n,k) for k in [4,18,26,51,975,923]],axis=0)
            summarize(mode+'-'+str(n),post,None,ev)
            summarize(mode+'-'+str(n)+'-half',.5*(post+raw),None,ev)

def main():
    tr,ca,ev=prepare()
    raw=ev['p']
    glob=cal(ca['rank'],raw)
    summarize("net",raw,None,ev)
    summarize("global",glob,None,ev)
    for mode in ('rank','delta','levels','shape'):
        for n in (8,32,96):
            post=np.mean([tree(tr,ca,ev,mode,n,k) for k in [4,18,26,51,975,923]],axis=0)
            summarize(mode+'-'+str(n),post,None,ev)
            summarize(mode+'-'+str(n)+'-half',.5*(post+raw),None,ev)

if __name__=="__main__":
    centered() if "center" in sys.argv else main()

