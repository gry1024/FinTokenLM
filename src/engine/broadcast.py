"""Fixed sender panel -> a market-wide message for disjoint recipients."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.special import ndtr,ndtri
from .market import SOURCE,BASE,GATE

CLIENTS=[a for a in SOURCE if a not in BASE][::3]

def panel(x,names):
    """Summaries of the last observed state only. x is T × A × features."""
    v={k:x[:,:,i].astype('d') for i,k in enumerate(names)}
    out={}; groups={}
    def add(name,arr,label):
        out[name]=arr; groups[name]=label
    def summarize(name,arr,label,basic=True):
        add('mean_'+name,arr.mean(1),label)
        if basic:
            add('med_'+name,np.median(arr,axis=1),label)
            add('std_'+name,arr.std(1),label)
    def log(x,eps=.10):return np.log(np.maximum(x+eps,.01))
    s=v['S']
    summarize('S',log(s),'simple')
    summarize('raw',s,'raw')
    summarize('alert',(s>GATE).astype(float),'raw',False)
    for k in (1,3,12,72,288):
        def f(key):return v[key+str(k)]
        def agg(key,u,label,more=True):summarize(key+str(k),u,label,more)
        vol=f('rv');cnt=f('count')
        agg('v',log(vol),'vol')
        agg('level',log(f('min')),'candle')
        agg('count',log(cnt),'rhythm')
        agg('q',log(f('notional')),'candle')
        agg('span',log(f('span')),'candle')
        agg('turn',f('changes'),'shape')
        agg('hit',f('jump'),'shape')
        agg('flip',f('reversal'),'shape')
        agg('absflow',abs(f('signed')),'flow')
        avg=f('body')*np.sqrt(12)/(s+.2)
        agg('trend',np.clip(avg,-4,4),'direction')
        agg('agreement',abs(avg).clip(0,4),'direction')
        for key,b,label in [('return',avg.clip(-4,4),'direction'),
                     ('sign',np.sign(f('body')),'direction'),('order',f('signed'),'flow')]:
            add('sync'+key+str(k),np.abs(b.mean(1)),label)
            add('asym'+key+str(k),-b.mean(1),label)
        if k>1:
            agg('pressure',f('high'),'shape',False)
            agg('iv',log(f('tick')),'shape')
            agg('range',log(f('span'))-log(vol),'shape')
            agg('slope',f('shape'),'direction')
            agg('fraction',f('count_share'),'rhythm')
            agg('mix',f('chop'),'shape')
    for i,j in ((1,12),(3,12),(3,72),(12,72),(12,288),(72,288)):
        for key,group in [('rv','slope'),('min','candle'),('notional','candle'),('count','rhythm'),('changes','rhythm')]:
            a=v[key+str(i)];b=v[key+str(j)]
            name='accel'+key+str(i)+'of'+str(j)
            summarize(name,log(a)-log(b),group)
            add('broad'+name,((a+.10)>(b+.10)*1.3).mean(1),group)
    cols=list(out)
    return np.column_stack(list(out.values())),cols,[groups[k] for k in cols]

def lognorm(p):return ndtri(np.clip(np.asarray(p,float),.00001,.99999))
def shift(p,loc,scale=1.):
    out=ndtr((lognorm(p)+loc)/scale)
    return np.where(p<=0.,0.,np.where(p>=1.,1.,out))

def hour(t,width=60):
    return ((t+width*30)//(width*60))%(1440//width)

def prior_mean(x,by,m,prior=10.):
    med=np.asarray(x.mean(0))
    accum=np.zeros((m,)+med.shape)
    np.add.at(accum,by,x)
    count=np.bincount(by,minlength=m).reshape((m,)+(1,)*med.ndim)
    return (accum+prior*med)/(count+prior)

