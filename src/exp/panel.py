"""Construct development records. All dates in the split refer to outcomes fully observed."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import GATE,utc,iso,ROOT,CACHE,SOURCE,BASE,NEW,save
from engine.fields import examples

def record(arg):
    asset,folder,step=arg
    x,t,y,u,names,groups=examples(asset,folder,step)
    mask=t>=utc('2026-09-01')
    return x[mask],t[mask],y[mask],u,names,groups

def assemble(folder,assets,step,dst,workers=3):
    xs=[];ys=[];scales=[]
    with ProcessPoolExecutor(workers) as pool:
        for a,item in zip(assets,pool.map(record,[(s,folder,step) for s in assets])):
            x,t,y,u,names,groups=item
            if xs:
                if (t!=clock).any():raise RuntimeError("time mismatch "+a)
            else:clock=t
            xs.append(x);ys.append(y);scales.append(u)
    save(dst,x=np.stack(xs,axis=1),y=np.stack(ys,axis=1),u=np.stack(scales),t=clock,
         assets=np.array(assets),names=np.array(names),groups=np.array(groups))
    print(str(dst),len(assets),len(names),len(clock),iso(clock[0]),iso(clock[-1]),flush=True)

class Panel:
    def __init__(self,file=None,exclude=()):
        with np.load(file or CACHE/'fields'/'dev.npz') as z:
            j=np.where(~np.isin(z['assets'],list(exclude)))[0]
            self.symbols=list(z['assets'][j])
            self.names=list(z['names'])
            self.groups=z['groups']
            self.t=z['t']
            self.u=z['u'][j]
            self.X=np.ascontiguousarray(z['x'][:,j,:].reshape(-1,len(self.names)))
            self.Y=z['y'][:,j,:].reshape(len(self.X),-1)
        self.a=len(self.symbols)
        self.s=self.X[:,self.names.index('S')].astype(float)
        self.id=np.tile(self.symbols,len(self.t))
        self.time=np.repeat(self.t,self.a)
        self.event=self.Y[:,0]>GATE
        self.core=np.isin(self.id,BASE)
    def cols(self,groups):
        if groups=='all':return np.arange(len(self.names))
        return np.where(np.isin(self.groups,groups.split()))[0]
    def between(self,date,to):return (self.time>=utc(date))&(self.time+3900<=utc(to))
    def fold(self):
        return (self.between('2026-09-01','2026-10-12'),self.between('2026-10-12','2026-11-05'),
                self.between('2026-11-05','2026-12-01'))
    def col(self,name):return self.X[:,self.names.index(name)]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--step',type=int,default=3600)
    parser.add_argument('--name',default='dev')
    a=parser.parse_args()
    assemble('slices',SOURCE,a.step,CACHE/'fields'/(a.name+'.npz'))

