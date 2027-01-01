"""An eight-word vocabulary for conditional probability errors. NumPy inference."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from .codec import AT,forecast,assign
from .market import GATE,ROOT,blocks
from .fields import values
from .law import channels,survival

KNOTS=np.array([0,.0005,.001,.002,.004,.008,.015,.02,.025,.035,.05,.07,.09,.10,.125,.15,.20,.25,.30,
              .35,.40,.45,.50,.55,.60,.65,.70,.75,.80,.85,.90,.95,.975,.99,.995,.999,1.])
METRIC=1.+3*((KNOTS>=.05)&(KNOTS<=.35))

def features(x,names,z):
    a,_,fa=channels(x,names,'latent')
    b,_,fb=channels(x,names,'stable')
    j=[i for i,name in enumerate(fb) if name not in fa]
    k=z.mean(0)
    q=survival(z,np.log(GATE)).mean(0)
    moments=np.column_stack([k[:,0],k[:,1],k[:,2]-k[:,0],k[:,3],k[:,4],z[:,:,0].std(0),q])
    h=np.column_stack([a,b[:,j],moments]).astype('f')
    return h,fa+[fb[i] for i in j]+['mu','sigma','diff','tail','mix','dispersion','gate']

def transform(p,tab,ids=None):
    i=np.searchsorted(KNOTS,p,side="right").clip(1,len(KNOTS)-1)
    w=((p-KNOTS[i-1])/(KNOTS[i]-KNOTS[i-1])).clip(0,1)
    if ids is None:ids=np.arange(len(p))
    if p.ndim>1:ids=ids[:,None]
    return (tab[ids,i-1]*(1-w)+tab[ids,i]*w).clip(0,1)

def route(h,tree):
    node=np.zeros(len(h),dtype=int)
    i=np.arange(len(node))
    while True:
        curr=node
        k=tree['feature'][curr]
        live=k>=0
        if not live.any():return node
        ix=i[live]
        j=curr[live]
        below=h[ix,k[live]]<=tree['cut'][j]
        node[ix]=np.where(below,tree['left'][j],tree['right'][j])

def message(h,trees):
    q=np.zeros((len(h),len(KNOTS)))
    for tree in trees:
        q+=tree['maps'][route(h,tree)]/len(trees)
    return q

class Revision:
    """A word is a stored monotone map from a base probability to an updated probability."""
    def __init__(self,path=None):
        cfg=path if isinstance(path,dict) else json.loads(Path(path or ROOT/'src/revisions/r8.json').read_text())
        self.meta=cfg['meta']
        self.table=np.asarray(cfg['table'])
        self.trees=[{k:np.asarray(v) for k,v in t.items()} for t in cfg['trees']]

    def predict(self,h,base):
        update=message(h,self.trees)
        idx=assign((update-KNOTS)*METRIC,(self.table-KNOTS)*METRIC)
        return dict(revision=transform(base,self.table,idx).astype('f'),
                    unbinned=transform(base,update).astype('f'),revision_ids=idx.astype('u1'))

    def records(self,engine,x,base):
        z=forecast(engine.models['trade'],x,engine.names)
        h,names=features(x,engine.names,z)
        if names!=self.meta['columns']:raise ValueError("prediction features")
        return self.predict(h,base)

    def snapshot(self,engine,tape,base):
        x=[]
        for a,g in sorted(tape.items()):
            b,t=blocks(g)
            q,_,_=values(b,t,engine.units[a])
            x.append(q[-12:])
        mat=np.vstack(x)
        z=forecast(engine.models['trade'],mat,engine.names)
        h,names=features(mat,engine.names,z)
        if names!=self.meta['columns']:raise ValueError("feature order")
        update=message(h,self.trees)
        ids=assign((update-KNOTS)*METRIC,(self.table-KNOTS)*METRIC).reshape(-1,12)
        return dict(revision=transform(base,self.table,ids[:,-1]).astype('f'),
                    unbinned=transform(base,update[11::12]).astype('f'),
                    revision_ids=ids.astype('u1'))

