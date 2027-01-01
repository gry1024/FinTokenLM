"""A distribution on hourly realized volatility, in local market units.

The encoder estimates two logistic components on log volatility. A single word is
later selected by comparing survival curves, not by comparing historical prices.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from .market import GATE

# Calendar, scale-invariant shape and multi-resolution activity.
def channels(data,names,mode="mix"):
    src=dict(zip(names,data.astype('f',copy=False).T))
    v=lambda key:src[key]
    m=mode in ['k','kplus','klean','kcompact']
    h=mode in ['har','har+']
    short=mode in ["lean","count","sparse","minimal","latent","movement","slope","wide2","stable2","trade","path","klean","kcompact"]
    more=short or mode in ['mix','wide','tech','all','relative','physical','no_time','plain','stable']
    f={}
    anchor=v('M') if m else v('S')
    log=lambda x:np.log(np.maximum(.0001,x))
    # Log-volatility is represented relative to a known price-only anchor.
    if mode not in ('relative','no_time'):
        f['level']=log(anchor/GATE)
    if mode!='no_time':
        for j in range(5):f['utc'+str(j)]=v('utc'+str(j))
    for k in (1,3,12,72,288):
        name=str(k)
        def field(s):return v(s+name)
        def put(s,z):f[s+name]=z
        price=field('min' if m else 'rv')
        put('scale',log((price+.22)/(anchor+.22)))
        if mode=='har':continue
        if k>1:
            typical=field("minMean" if m else "mean")
            put('timeShare',np.sqrt(12)*typical/(price+.08))
            put('pressure',field('minHot' if m else 'high'))
        put('absMove',np.arcsinh(np.abs(field('body'))/(price+.2)))
        put('move',np.arcsinh(field('body')/(price+.2)))
        put('range',log((field('span')+.08)/(price+.25)))
        if mode=='har+':continue
        if k in [3,12,72,288]:
            put('turnover',log(.08+field('notional')))
            put('linearity',field('shape'))
            put('line',log((field('line')+.15)/(price+.25)))
        if short or mode in ('kplus','plain','mix','physical','wide','tech','relative','all','no_time'):
            put('traffic',log(.08+field('count')))
            if k in (3,12,288):
                put('buyers',field('signed'))
                put('flow',field('aggressor'))
                put('pace',field('minute_act'))
        if more:
            put('changes',np.arcsin(np.sqrt(np.clip(field('changes'),0,1))))
            put('jump',field('jump'))
            if k>1:
                put('ratio',log(.15+field('variance_ratio')))
                put('shock',field('shock'))
                put('impact',log(.04+field('tick')))
                put('speed',log(.3+field('speed')))
                put('zigzag',field('reversal'))
                put('fullpath',log((field('path')+.15)/(price+.25)))
                put('joint',np.sqrt(12)*field('mean')/(field('rv')+.35))
            if mode in ('wide','all') and k>1:
                put('shape',field('micro'))
                put('run',np.abs(field('run')))
                put('grid',field('traded'))
                put('rate',field('quiet'))
                put('turn',field('tradeSize'))
                put('size',log(.1+field('size')))
                put('cluster',field('fragment')/np.sqrt(field('count')+.1))
                put('flowprice',field('response'))
    if mode in ('mix','wide','relative','physical','no_time','all'):
        for k in (3,12,72,288):
            f['microstructure'+str(k)]=log(.01+v(f'rv{k}')/(v(f'changes{k}').clip(.001)**.5))
            f['perTrade'+str(k)]=log((.2+v(f'count{k}'))/(.15+v(f'rv{k}'))**2)
    if mode in ('mix','wide','all','physical','no_time'):
        f['liquidity']=v('nBase')
        f['nominal']=v('qBase')
        f['unit']=v('rvBase')
    if mode in ('stable','plain','physical'):
        f={a:b for a,b in f.items() if a.startswith(('level','utc','scale','timeShare','joint','absMove','pressure','changes','jump','line','traffic','speed','ratio','zigzag','impact','liquidity','nominal','unit','range'))}
    if short:
        tags=('level','utc','scale','timeShare','pressure','absMove','range','traffic','changes','jump','ratio','impact')
        prefix={
            "lean":('level','utc','scale','timeShare','absMove','traffic','changes','impact'),
            "minimal":('level','utc','scale','timeShare','absMove'),
            "movement":('level','utc','scale','timeShare','absMove','changes','impact','ratio','jump'),
            "sparse":tags,
            "latent":('utc','scale','timeShare','absMove','traffic','changes','impact','ratio','jump','range'),
            "slope":('level','utc','scale','timeShare','pressure','changes','impact','ratio','jump','linearity'),
            "wide2":tags+('zigzag','speed','joint'),
            "stable2":('level','utc','scale','timeShare','range','traffic','changes','speed','pressure','joint'),
            "count":('level','utc','scale','timeShare','absMove','traffic','changes','impact','pace','flow'),
            "trade":('level','utc','scale','timeShare','absMove','traffic','changes','impact','ratio','buyers','flow'),
            "path":('level','utc','scale','timeShare','absMove','traffic','changes','impact','ratio','fullpath','zigzag','speed','range'),
            "klean":('level','utc','scale','timeShare','absMove','range','traffic','pace','buyers','flow'),
            "kcompact":('level','utc','scale','timeShare','absMove','range','line','turnover'),
        }
        f={k:v for k,v in f.items() if k.startswith(prefix[mode])}
    x=np.column_stack(list(f.values())).astype('f')
    return x,anchor.astype('f'),list(f)

def softplus(x):return np.logaddexp(x,0)
def transform(theta):
    # All locations are log multipliers of a geometric 1h/6h anchor.
    loc=.3*theta[...,0]
    core=.035+.18*softplus(theta[...,1])
    offset=.06+.55*softplus(theta[...,2])
    tail=.05+.32*softplus(theta[...,3])
    mix=.025+.65*expit(theta[...,4]-1.25)
    return np.stack([loc,core,loc+offset,tail,mix],axis=-1)

def survival(z,threshold):
    z=np.asarray(z)
    a,b,c,d,w=np.moveaxis(z,-1,0)
    return (1-w)*expit((a-threshold)/b)+w*expit((c-threshold)/d)

def curve(components,grid):
    return survival(components[...,None,:],grid)

def absolute(z,scale):
    z=z.copy(); z[...,0]+=np.log(scale);z[...,2]+=np.log(scale)
    return z

def quantiles(z,tau):
    q=1-np.asarray(tau,float)
    low=np.full((*z.shape[:-1],len(q)),-12.)
    high=np.full_like(low,12.)
    for _ in range(36):
        mid=.5*(low+high)
        up=curve(z,mid)>q
        low=np.where(up,mid,low)
        high=np.where(up,high,mid)
    return np.exp(.5*(low+high))

def forward(spec,x):
    u=((x-spec["mean"])/spec["sd"]).clip(-4,4)
    for k,(w,b) in enumerate(spec["layers"]):
        u=u@np.asarray(w).T+b
        if k<len(spec['layers'])-1:u=u*expit(u)
    return transform(u)

def infer(net,rows,names):
    x,a,_=channels(rows,names,net['mode'])
    return absolute(forward(net,x),a)

