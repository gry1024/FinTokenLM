"""Development screen. The 16 senders and all client assets are disjoint."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from exp.pit_source import HERE,DATA
from exp.panel import Panel
from engine.market import CACHE,BASE,GATE,utc,save
from engine.broadcast import *
from engine.law import survival

def prep():
    path=HERE/'market.npz'
    if path.exists():
        with np.load(path) as v:return {k:v[k] for k in v.files}
    p=Panel(DATA)
    with np.load(HERE/'dev.npz') as z:
        i=z['idx']
        q=survival(z['z'].astype('d'),np.log(GATE)).mean(0).reshape(-1,p.a)
        rank=z['exceed'].reshape(-1,p.a)
    x=p.X[i].reshape(-1,p.a,len(p.names))[:,np.isin(p.symbols,BASE)]
    u,names,grp=panel(x,p.names)
    data=dict(t=p.time[i][::p.a],symbols=np.array(p.symbols),x=u,cols=np.array(names),grp=np.array(grp),
              p=q,v=rank,y=p.Y[i,0].reshape(q.shape)/GATE)
    save(path,**data)
    return data

def regress(X,y,alpha):
    centered=X-X.mean(0)
    z=y-y.mean(0)
    return np.linalg.solve(centered.T@centered+np.eye(X.shape[1])*alpha,centered.T@z)

class Run:
    def __init__(self,data,who="client",clock=60):
        self.data=data
        x,t,p,v,y=[data[k] for k in ('x','t','p','v','y')]
        train=t+3900<=utc("2026-11-01")
        ev=(t>=utc("2026-11-01"))&(t%3600==0)
        sender=np.isin(data['symbols'],BASE)
        fit={'sender':sender,'client':~sender,'all':np.ones_like(sender)}[who]
        test=~sender
        self.evaluation=ev
        self.allx=x
        self.mask=train
        self.names=data['cols'];self.groups=data['grp']
        self.p=p[ev][:,test]
        self.y=y[ev][:,test]
        self.event=self.y>1.
        self.t=t[ev]
        self.val=x[ev]
        self.sender=sender
        self.fit=fit
        self.test=test
        self.clients=data['symbols'][test]
        h=hour(t,clock)
        self.ct=h[train]
        self.ce=h[ev]
        self.trx=x[train]
        score=-lognorm(v[train][:,fit])
        self.score=score
        self.tr_rank=score.mean(1)
        self.evr=-lognorm(v[ev][:,test]).mean(1)
        self.clock=prior_mean(self.tr_rank,self.ct,1440//clock,12.)
        self.clock-=self.clock.mean()
        self.r=self.tr_rank-self.clock[self.ct]
        self.tev=self.clock[self.ce]
        d=self.trx.mean(0)
        sd=self.trx.std(0).clip(1e-4)
        a=((x-d)/sd).clip(-3,3)
        self.climatology=prior_mean(a[train],self.ct,1440//clock,16.)
        a=a-self.climatology[h]
        self.X=a[train]
        self.V=a[ev]
        self.base=(self.p-self.event)**2
        self.err=(shift(self.p,self.tev[:,None])-self.event)**2
        self.g=np.isin(self.clients,CLIENTS)
        self.corr=lambda a:np.corrcoef(a,self.evr-self.tev)[0,1]
    def features(self,g):
        if g=="all":return np.arange(len(self.groups))
        if g.startswith("k:"):return np.where(np.isin(self.names,g[2:].split()))[0]
        return np.where(np.isin(self.groups,g.split()))[0]
    def ridge(self,g,alpha=1.,signal=None):
        u=self.features(g)
        y=self.r if signal is None else signal
        b=regress(self.X[:,u],y,alpha*len(self.X))
        return (self.V[:,u]-self.X[:,u].mean(0))@b
    def gain(self,d):
        ps=shift(self.p,(self.tev+d)[:,None])
        err=(ps-self.event)**2
        bs=err.mean()
        v,g=self.err,self.g
        skill=100*(1-bs/v.mean())
        core=100*(1-err[:,g].mean()/v[:,g].mean())
        n=(err.mean(0)<v.mean(0)).sum()
        cost=0
        for a in [.1,.2]:
            cost+=((ps>=a)*(a-self.event.astype('d'))).sum()
        return np.array([skill,core,float(n),self.corr(d),100*(1-bs/self.base.mean()),cost])
def main():
    data=prep()
    for phase in ("sender","client"):
        run=Run(data,phase)
        print(phase,'base',run.base.mean(),'clock',run.err.mean(),'N',len(run.t),'y',run.event.mean(),flush=True)
        for mode in ("simple","raw","vol","slope","candle","direction","rhythm","shape","flow","vol slope",
                    "vol slope direction","vol slope direction shape rhythm","simple slope rhythm","all"):
            rows=np.array([run.gain(run.ridge(mode,z)) for z in (.05,.2,1.,5.,20.)])
            i=np.argmax(rows[:,0])
            print(f"{mode:36} dev",np.round(rows[:,0],3),'top',np.round(rows[i],3),flush=True)
if __name__=='__main__':main()

