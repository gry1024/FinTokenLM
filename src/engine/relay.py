"""Learn a finite vocabulary for a shared conditional distribution update.

Sender and recipient markets are disjoint. Each update shifts the probit scale.
A receiver needs its local historical data, public clock, frozen parameters, and one ID.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from scipy.special import ndtr,ndtri
from .market import SOURCE,BASE,ROOT,GATE,blocks
from .fields import values

CLIENTS=[a for a in SOURCE if a not in BASE][::3]
HORIZONS=(1,3,12,72,288)
NAMES=[field+str(j) for j in HORIZONS for field in ('down','fall','level')]
FULL=list(range(15))

def lognorm(p):return ndtri(np.clip(np.asarray(p,float),.00001,.99999))

def shift(p,delta):
    p=np.asarray(p)
    out=ndtr(lognorm(p)+delta)
    return np.where(p<=0.,0.,np.where(p>=1.,1.,out))

def hour(t,width=60):
    return ((np.asarray(t)+width*30)//(width*60))%(1440//width)

def signals(x,names):
    """Time × market × 15. A client can also supply a single row."""
    s=x[...,names.index('S')].astype('d')
    cols=[]
    for horizon in HORIZONS:
        r=x[...,names.index('body'+str(horizon))].astype('d')
        v=x[...,names.index('rv'+str(horizon))].astype('d')
        cols.extend([-np.sign(r),np.clip(-r*np.sqrt(12)/(s+.2),-4.,4.),np.log(v+.1)])
    return np.stack(cols,axis=-1)

def common(h):
    """Same feature meanings. The median guards the scale summary against an isolated jump."""
    z=h.mean(axis=-2)
    z[...,2::3]=np.median(h[...,2::3],axis=-2)
    return z

def normalize(h,t,norm):
    a=(h-np.asarray(norm['center']))/np.asarray(norm['sd'])
    clock=np.asarray(norm['clock'])[hour(t)]
    if a.ndim==3:clock=clock[:,None,:]
    return a.clip(-3,3)-clock-np.asarray(norm['offset'])

def code(z,centers):
    centers=np.asarray(centers)
    return np.searchsorted((centers[:-1]+centers[1:])*.5,z).astype('u1')

class Relay:
    def __init__(self,params=None):
        self.spec=params if isinstance(params,dict) else json.loads(Path(params or ROOT/'src/relay/params.json').read_text())
        self.centers=np.asarray(self.spec['centers'])
        self.w=np.asarray(self.spec['beta'])
        self.lw=np.asarray(self.spec['local_beta'])
        self.clock=np.asarray(self.spec['time_shift'])

    def send(self,h,t):
        z=normalize(common(h),t,self.spec['shared'])
        return z@self.w

    def local(self,h,t):
        return normalize(h,t,self.spec['individual'])@self.lw + self.clock[hour(t)][:,None]

    def receive(self,p,base,ids):
        correction=base+self.centers[ids][:,None]
        return shift(p,correction[...,None] if p.ndim==3 else correction)

    def forecast(self,sender,local,t,p,more=True):
        z=self.send(sender,t)
        ids=code(z,self.centers)
        base=self.local(local,t)
        def score(mu):
            return shift(p,mu[...,None] if p.ndim==3 else mu).astype('f')
        result=dict(local=score(base),signal=self.receive(p,base,ids).astype('f'),factor=score(base+z[:,None]),
                    signal_id=ids,side=z,adjust=base)
        if more:
            result['time_only']=score(self.clock[hour(t)][:,None])
            summary=normalize(common(sender),t,self.spec['shared'])
            for key,beta in self.spec.get("ablations",{}).items():
                d=summary@np.asarray(beta)
                result[key]=score(base+d[:,None])
        return result

def historical_state(engine,tape):
    x=[]
    for a,g in sorted(tape.items()):
        b,t=blocks(g)
        u,_,_=values(b,t,engine.units[a])
        x.append(u[-12:])
    x=np.stack(x,axis=1)
    return t[-12:],signals(x,engine.names),x

