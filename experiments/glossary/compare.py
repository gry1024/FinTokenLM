"""Conditional separation. Resample entire UTC blocks across simultaneous assets."""
from twins import KINDS,CUTS
from observe import *
NREP=5000

def merge(periods):
    parts=[]
    sizes=[]
    for j,period in enumerate(periods):
        with np.load(OUT/f'{period}-comparison.npz') as z:
            part={k:z[k] for k in ('t','tix','codes','a','raw','p','y','book','manual')}
            parts.append(part)
            part['month']=np.full(len(part['t']),j)
            sizes.append(int(z['clock_size']))
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]},sizes


def bootstrap(d,sizes,days=7):
    rng=np.random.default_rng(9321+days)
    chunks=[]
    for month,n in enumerate(sizes):
        width=days*288
        lengths=np.minimum(width,n-np.arange(0,n,width))
        start=rng.integers(n,size=(NREP,len(lengths)))
        use=d['month']==month
        chunks.append((use,d['tix'][use],n,start,start+lengths))
    def draw(x):
        y=np.zeros(NREP)
        for use,tix,n,start,end in chunks:
            v=np.bincount(tix,weights=x[use],minlength=n)
            sums=np.r_[0.,np.tile(v,2).cumsum()]
            y+=(sums[end]-sums[start]).sum(axis=1)
        return y
    return draw


def ci(values):
    z=values[np.isfinite(values)]
    return np.quantile(z,[.025,.975]).tolist() if len(z)>10 else None

def safe_ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)

def readout(d,draw,target,mask,names=KINDS):
    y=d['y'][:,:,EVENTS.index(target)]
    p=d['p'][:,:,EVENTS.index(target),:]
    loss=((p-y[:,:,None])**2).mean(axis=1)
    primary=loss[:,1]
    w=draw(np.where(mask,primary,0))
    stats={}
    for kind in names:
        other=loss[:,KINDS.index(kind)]
        if kind=='w':continue
        b=draw(np.where(mask,other,0))
        rel=100*(1-safe_ratio(w,b))
        stats[kind]=dict(loss=float(other[mask].mean()),gain=float(100*(1-primary[mask].mean()/other[mask].mean())),
                         interval=ci(rel))
    return dict(n=int(mask.sum()),w=float(primary[mask].mean()),frequency=float(y[mask].mean()),controls=stats)


def separate(d,draw,target,limit=0.,use_book=False,mask=None):
    idx=EVENTS.index(target)
    y=d['y'][:,:,idx].astype(float)
    p=d['book'][:,:,idx] if use_book else d['p'][:,:,idx,1]
    q=p[:,0]-p[:,1]
    keep=(q!=0)&(np.abs(q)>=limit)
    if mask is not None:keep&=mask
    actual=(y[:,0]-y[:,1])*np.sign(q)
    hi=np.where(q>0,y[:,0],y[:,1])
    lo=np.where(q>0,y[:,1],y[:,0])
    # Proper-score test of the allocation of the same average risk.
    # Paired means are analytic controls, not deployable estimates.
    allocation=((y-p.mean(1)[:,None])**2-(y-p)**2).mean(axis=1)
    if not keep.any():return {'n':0}
    n=draw(keep)
    a=draw(np.where(keep,actual,0.))
    change=draw(np.where(keep,allocation,0.))
    month=[(int(k.sum()),float(actual[k].mean())) for j in np.unique(d['month'])
           if np.any(k:=(keep&(d['month']==j)))]
    omitted=[]
    for symbol in range(16):
        subset=keep&(d['a']!=symbol).all(axis=1)
        if subset.any():omitted.append(actual[subset].mean())
    return dict(n=int(keep.sum()),timestamps=len(np.unique(d['t'][keep])),high=float(hi[keep].mean()),low=float(lo[keep].mean()),
                delta=float(actual[keep].mean()),interval=ci(safe_ratio(a,n)),expected=float(abs(q[keep]).mean()),
                allocation=float(allocation[keep].mean()),allocation_ci=ci(safe_ratio(change,n)),
                win=int((actual[keep]>0).sum()),loss=int((actual[keep]<0).sum()),
                loo=[min(omitted),max(omitted)] if omitted else None,months=month)


def report(periods):
    d,sizes=merge(periods)
    rows=d['raw']
    masks=dict(all=np.ones(len(rows),bool),long=rows[:,8]<=CUTS['long'],
               tighter=(rows[:,4]<=1.05)&(rows[:,5]<=1.10)&(rows[:,6]<=.25)&(rows[:,7]<=.20),
               sameManual=d['manual'][:,0]==d['manual'][:,1],hour=d['t']%3600==0)
    info=dict(n=len(rows),origins=len(np.unique(d['t'])),totalOrigins=sum(sizes),
              differentW=int(np.sum(d['codes'][:,0,0]!=d['codes'][:,1,0])),
              sameManual=int(masks['sameManual'].sum()),
              median=dict(zip(('level','trades','path','end','long'),np.median(rows[:,4:],axis=0).tolist())))
    print('matched',info,flush=True)
    draw=bootstrap(d,sizes)
    result={}
    for key in ('risk','amp','count','up','buy','jump'):
        scores=readout(d,draw,key,masks['all'])
        relative=separate(d,draw,key)
        material=separate(d,draw,key,.05)
        special=dict()
        if key!='risk':
            special['book']=separate(d,draw,key,.05,True)
        if key in ('risk','amp','count'):
            special['robust']={name:dict(performance=readout(d,draw,key,mask,['r','manual']),
                                         outcome=separate(d,draw,key,mask=mask))
                               for name,mask in masks.items() if name!='all' and mask.any()}
        result[key]=dict(performance=scores,separation=relative,material=material,**special)
        print(key,round(scores['w'],6),[(k,round(v['gain'],3)) for k,v in scores['controls'].items()],
              'orientation',relative['n'],round(relative['delta']*100,3),np.round(np.array(relative['interval'])*100,3),
              'material',material['n'],round(material.get('delta',0)*100,3),flush=True)
    for days in (3,14):
        draw=bootstrap(d,sizes,days)
        for key in ('risk','amp','count'):
            result[key][str(days)]=dict(base=readout(d,draw,key,masks['all'],['r','manual'])['controls'],
                                       orientation=separate(d,draw,key)['interval'])
    return dict(summary=info,tasks=result)


if __name__=='__main__':
    reports={}
    for key,periods in [('dec',['blind']),('annual',PERIODS)]:
        reports[key]=report(periods)
        write(ROOT/'matched.json',reports)
