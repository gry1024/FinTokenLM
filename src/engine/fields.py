"""One bounded, causal state: market scale + context + intrabar shape, intensity and pace.

All rolling operations are right aligned. Windows use only closed bars. The longest
lookback is 288 five-minute blocks. A 25-hour tape supports the last 12 complete states.
"""
from __future__ import annotations
import json
import numpy as np
from .market import utc, GATE, CACHE, COLUMNS
from scipy.ndimage import maximum_filter1d

SCALES=(1,3,12,72,288)
def total(x,k):
    v=np.r_[0.,np.cumsum(x,dtype=float)]
    a=v[1:].copy()
    a[k:]-=v[1:-k]
    return a

def mean(x,k):return total(x,k)/k
def peak(x,k):return maximum_filter1d(x,k,origin=(k-1)//2,mode='nearest')
def divide(a,b,floor=1e-5):return a/np.maximum(b,floor)

def values(b,t,u):
    arr=dict(zip(COLUMNS,b.T))
    field={}; family={}
    def add(group,name,vec):
        field[name]=vec
        family[name]=group
    def ts(key):return arr[key]
    tau=t%(86400)
    a=tau*2*np.pi/86400
    dow=(t//86400+3)%7
    for j,v in enumerate([np.sin(a),np.cos(a),np.sin(a*2),np.cos(a*2),dow>=5,(dow==0),np.minimum(tau,86400-tau)<1800]):
        add("time","utc"+str(j),v)
    unit,amount,num=u
    # History-only unit scaled quantities.
    rv=ts('rv')/unit
    v=rv**2
    r=ts('r')/unit
    m=ts('rv1')/unit
    n=ts('n'); q=ts('q')
    range_=ts('range')/unit
    a1=ts('active1')/5
    changes=ts('changes')/20
    a2=ts('active')/20
    flow=ts("flow")
    sign=flow*np.sign(r)
    x={k:np.sqrt(12*mean(v,k)) for k in SCALES}
    h={k:np.sqrt(12*mean(m*m,k)) for k in SCALES}
    dual=np.maximum(x[12],.10)**.7*np.maximum(x[72],.10)**.3
    dual_m=np.maximum(h[12],.10)**.7*np.maximum(h[72],.10)**.3
    add("dual","S",dual)
    add("candle","M",dual_m)
    for k in SCALES:
        key=lambda group,name,vec:add(group,name+str(k),vec)
        key("har","rv",x[k])
        key("candle","min",h[k])
        key("candle","span",mean(range_,k))
        key("candle","body",total(r,k)/k**.5)
        key("candle","notional",mean(q,k)/amount)
        key("candle","line",mean(ts('path1')/unit,k))
        key("activity","count",mean(n,k)/num)
        key("activity","minute_act",mean(a1,k))
        key("activity","signed",divide(total(flow*q,k),total(q,k)))
        key("activity","aggressor",mean(ts('flow1'),k))
        key("activity","size",divide(total(q,k),total(n,k))*num/amount)
        key("intra","jump",divide(peak(ts("rvmax")/unit,k),x[k]*np.sqrt(k/12)))
        key("intra","path",mean(ts("path")/unit,k))
        key("intra","reversal",mean(ts('flip'),k))
        key("intra","traded",mean(a2,k))
        key("intra","changes",mean(changes,k))
        key("intra","variance_ratio",divide(h[k],x[k],.1))
        key("intra","speed",divide(x[k],np.sqrt(12*mean(n,k)/num),.1))
        key("intra","run",divide(total(r,k),np.sqrt(total(v,k)),.1))
        if k>=3:
            key("candle","minMean",mean(m,k))
            key("candle","minMax",peak(m,k))
            key("candle","minHot",mean(m>2.5,k))
            key("candle","shape",divide(np.abs(total(r,k)),total(range_,k)))
            key("candle","wicks",mean(range_-np.abs(r),k))
            key("activity","count_max",peak(n,k)/num)
            key("activity","response",mean(sign,k))
            key("activity","count_share",divide(peak(n,k),total(n,k)))
            key("intra","mean",mean(rv,k))
            key("intra","high",mean(rv>2.5,k))
            key("intra","shock",divide(peak(rv,k),x[k]*np.sqrt(k/12)))
            key("intra","quiet",mean(v<1e-8,k))
            key("intra","fragment",mean(np.sqrt(n/num),k))
            key("intra","micro",mean(ts("flow15")-ts("flow1"),k))
            key("intra","chop",divide(mean(rv,k),np.sqrt(mean(v,k)),.1))
            key("intra","tradeSize",np.log1p(mean(q,k)/amount)-2*np.log1p(mean(rv,k)))
    for j,k in ((1,12),(3,12),(12,72),(12,288),(72,288)):
        pair=str(j)+'_'+str(k)
        add("har","speed"+pair,(x[j]+.05)/(x[k]+.05))
        add("candle","mSpeed"+pair,(h[j]+.05)/(h[k]+.05))
        add("candle","qSpeed"+pair,(mean(q,j)+1)/(mean(q,k)+1))
        add("activity","nSpeed"+pair,(mean(n,j)+.1)/(mean(n,k)+.1))
    # The prior level of the past day and the main jump near the end have different effects.
    for key,vec in [('nBase',np.log1p(num)),('qBase',np.log1p(amount)),('rvBase',np.log(unit))]:
        add('scale',key,np.zeros_like(rv)+vec)
    for k in (3,12,72,288):
        add('intra','tick'+str(k),divide(total(ts("path")/unit,k),total(ts('changes'),k)))
        add('intra','impact'+str(k),divide(mean(range_,k),np.sqrt(mean(n,k)/num),.1))
        add('intra','tail'+str(k),mean(ts("qmax"),k))
    add("intra","lastFlow",ts("endn")/np.maximum(n,1))
    add("intra","lastShock",divide(ts("endrv"),ts("rv")))
    add("intra","reversalNow",ts("signed_reversal")/unit)
    add("intra","rvLast",ts("rmax")/unit)
    add("intra","first",ts("vol25")/unit)
    add("intra","peakCnt",ts("peakn")/np.maximum(n,1))
    add("candle","position",ts("close_range"))
    add("candle","minLast",ts("last1")/unit)
    names=list(field)
    return np.column_stack([field[k] for k in names]).astype('f'),names,[family[k] for k in names]

def targets(b,ix,u):
    # Five-minute buffer. An origin after block i predicts the hour i+2 through i+13.
    labels=b[ix[:,None]+np.arange(2,14)]
    vol=labels[:,:,11]/u[0]
    activity=labels[:,:,4].sum(1)/u[2]/12
    peak=vol.max(1)
    return np.column_stack([np.sqrt((vol**2).sum(1)),peak,activity,labels[:,:,0].sum(1)/u[0],
                            labels[:,:,5].sum(1)/u[1]/12,
                            np.sqrt((vol[:,:3]**2).sum(1)),np.sqrt((vol[:,6:]**2).sum(1))])

def series(sym,folder='slices'):
    with np.load(CACHE/folder/(sym+'.npz')) as z:
        b=z['b']; t=z['t']
    with np.load(CACHE/"slices"/(sym+'.npz')) as z:
        u=np.asarray(json.loads(str(z['description']))['scale'])
    return b,t,u

def examples(sym,folder='slices',step=3600,offset=0,warmup=300):
    b,t,u=series(sym,folder)
    ix=np.arange(warmup-1,len(t)-13)
    ix=ix[(t[ix]%step)==offset]
    x,names,groups=values(b,t,u)
    return x[ix],t[ix],targets(b,ix,u),u,names,groups

