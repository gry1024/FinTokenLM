"""A shared UTC clock and synchronized, closed public spot data. No API key."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from threading import local
from pathlib import Path
import time

import numpy as np
import requests

from .grid import grid
from .market import BASE, CACHE, save

HISTORY=25*3600
ENDPOINT="https://api.binance.com/api/v3/"
LOCAL=local()
PRELOAD=CACHE/"ticker"/"latest.npz"

def request(path,**params):
    if not hasattr(LOCAL,"session"):
        LOCAL.session=requests.Session()
    for k in range(3):
        try:
            r=LOCAL.session.get(ENDPOINT+path,params=params,timeout=(6,12))
            if r.status_code in (418,429):
                wait=int(r.headers.get("Retry-After",60))
                time.sleep(max(1,wait))
                raise RuntimeError(f"source rate limit, paused for {wait}s")
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if k==2:raise
            time.sleep(1+k*2)

def now():
    return int(request("time")["serverTime"])

def page(asset,interval,begin,stop):
    step=1 if interval=="1s" else 60
    rows=request("klines",symbol=asset+"USDT",interval=interval,startTime=begin*1000,
                    endTime=stop*1000-1,limit=(stop-begin)//step)
    data=np.asarray([[r[j] for j in (0,1,2,3,4,7,8,10,6)] for r in rows],dtype="d")
    ts=np.arange(begin,stop,step)*1000
    if (len(rows)!=len(ts) or not np.array_equal(data[:,0],ts) or
            not np.array_equal(data[:,8],ts+step*1000-1)):
        raise ValueError(f"incomplete {asset} {interval} {begin}..{stop}")
    return data

def fetch(asset,begin,stop):
    def sequence(interval,n):
        return np.concatenate([page(asset,interval,t,min(stop,t+n)) for t in range(begin,stop,n)])
    sec=sequence("1s",900)
    m=sequence("1m",54000)
    return grid(sec,m),m

def arrays(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

class Tape:
    """The first packet covers 25h. Later packets only append previously unseen observations."""
    def __init__(self,warm=None,names=None):
        self.names=sorted(names or BASE)
        self.stop=None
        self.g=self.m=None
        if warm is not None and Path(warm).exists():
            p=arrays(warm)
            if "g" in p:
                if list(p['assets'])!=self.names:raise ValueError("universe mismatch")
                self.g,self.m=p["g"],p["m"]
            else:
                self.g=np.stack([p[s+"g"][:,:8] for s in self.names])
                self.m=np.stack([p[s+"m"][:,:9] for s in self.names])
            self.stop=(int(self.g[0,-1,0])+1)*15
        self.start=self.stop-HISTORY if self.stop is not None else None

    def update(self,t):
        begin=t-HISTORY if self.stop is None else max(t-HISTORY,self.stop)
        if begin>t or t%300:raise ValueError("cutoff must be causal and on a 5m boundary")
        if begin<t:
            with ThreadPoolExecutor(5) as pool:
                segments=list(pool.map(lambda a:fetch(a,begin,t),self.names))
            g,m=(np.stack(x) for x in zip(*segments))
            self.append(g,m)
        return self

    def append(self,g,m):
        start=int(g[0,0,0])*15
        if self.g is None or self.stop!=start:
            self.g,self.m=g,m
        else:
            self.g=np.concatenate((self.g,g),axis=1)[:,-HISTORY//15:]
            self.m=np.concatenate((self.m,m),axis=1)[:,-HISTORY//60:]
        self.stop=(int(self.g[0,-1,0])+1)*15
        self.start=int(self.g[0,0,0])*15
        if self.stop-self.start!=HISTORY:raise ValueError("missing warmup")

    def packet(self,since=None):
        begin=self.start if since is None else max(since,self.start)
        if begin>=self.stop:raise ValueError("packet would be empty")
        ix=begin-self.start
        return dict(g=self.g[:,ix//15:],m=self.m[:,ix//60:],assets=np.array(self.names))

    def view(self):
        return dict(zip(self.names,self.g))

    def save(self,path=PRELOAD):
        save(path,**self.packet())

    def actual(self,t):
        """240 log changes. First close is just before the start of the target."""
        i=(t+300-self.start)//15-1
        if i<0 or t+3900>self.stop:raise ValueError("target has not closed")
        closes=self.g[:,i:i+241,4]
        return np.linalg.norm(np.diff(np.log(closes),axis=1)*1e4,axis=1)

