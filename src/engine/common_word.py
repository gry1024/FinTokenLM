"""A word shared by many recipients. Only the sender aggregates data across markets."""
from __future__ import annotations
import json
import numpy as np
from .market import ROOT,BASE
from .relay import normalize,common,hour,code,lognorm,shift,ndtr,ndtri

PROB=np.array([0,.0001,.0005,.001,.003,.005,.01,.02,.04,.06,.08,.10,.125,.15,.18,.20,.25,.3,.35,.4,
                .45,.50,.55,.60,.65,.70,.75,.8,.85,.90,.95,.975,.99,.995,.999,.9999,1.])
WEIGHT=np.sqrt(np.maximum(1.e-3,PROB*(1-PROB)))

def curves(x,cfg):
    u=ndtri(PROB[1:-1])
    mu=x@np.asarray(cfg["beta"])
    ls=x@np.asarray(cfg["scale_beta"])*cfg['scale_weight']
    body=ndtr(mu[:,None]+u[None,:]*(1-ls[:,None]))
    tab=np.column_stack([np.zeros(len(x)),body,np.ones(len(x))])
    return np.maximum.accumulate(tab,axis=1)

def assign(tab,book):
    diff=(tab[:,None,:]-book[None,:,:])*WEIGHT
    return np.argmin(np.einsum('ijk,ijk->ij',diff,diff),axis=1).astype('u1')

def revise(q,table):
    """Piecewise linear, monotone probability update. One table row per time, shared by all markets."""
    j=np.searchsorted(PROB,q,side='right').clip(1,len(PROB)-1)
    a=(q-PROB[j-1])/(PROB[j]-PROB[j-1])
    ix=np.arange(len(q)).reshape((len(q),)+(1,)*(q.ndim-1))
    return (table[ix,j-1]*(1-a)+table[ix,j]*a).astype('f')

def shifted(q,delta):
    return shift(q,delta[...,None] if q.ndim==3 else delta).astype('f')

class Listener:
    """The client has no member holding the input data of the sender."""
    def __init__(self,spec):
        self.cfg=spec
        self.table=np.array(spec['table'])
    def base(self,client,t,p):
        h=normalize(client,t,self.cfg['individual'])
        mu=np.asarray(self.cfg["time_shift"])[hour(t),None]+h@np.asarray(self.cfg['local_beta'])
        return shifted(p,mu)
    def receive(self,client,t,p,message):
        return revise(self.base(client,t,p),self.table[message])

class CommonWord:
    def __init__(self,path=None):
        if isinstance(path,dict):cfg=path
        else:
            from pathlib import Path
            cfg=json.loads(Path(path or ROOT/'src/relay/market.json').read_text())
        self.spec=cfg
        self.table=np.asarray(cfg['table'])
        keys=('table','individual','local_beta','time_shift')
        self.listener=Listener({k:cfg[k] for k in keys})
    def state(self,h,t):
        return normalize(common(h),t,self.spec['shared'])
    def send(self,h,t):
        return assign(curves(self.state(h,t),self.spec),self.table)
    def evaluate(self,sender,local,t,p,details=True):
        """Same input sequences, master local forecast, horizon and receiver for each test."""
        c=self.spec
        x=self.state(sender,t)
        z=curves(x,c)
        ids=assign(z,self.table)
        h=normalize(local,t,c['individual'])
        clk=np.asarray(c['time_shift'])[hour(t),None]
        baseline=shifted(p,clk+h@np.asarray(c['refit']))
        solo=self.listener.base(local,t,p)
        out=dict(independent=baseline,silence=solo,community=revise(solo,self.table[ids]),
                 exact=revise(solo,z),message=ids)
        if details:
            out['utc']=shifted(p,clk)
            out['independent_equal']=shifted(p,clk+h@np.asarray(c['refit_equal']))
            out['mean_clock']=revise(solo,np.asarray(c['clock_table'])[hour(t)])
            for name,info in c['others'].items():
                d=x@np.asarray(info['beta'])
                bias=clk+h@np.asarray(info['local'])
                out[name+'_continuous']=shifted(p,bias+d[:,None])
                bins=np.asarray(info['centers'])
                out[name]=shifted(p,bias+bins[code(d,bins)][:,None])
        return out

