"""Can a small set of named microstructure features replace the learned ID?"""
from twins import *
from compare import bootstrap,safe_ratio,ci
from describe import tags
SCHEMES={
 'active':('active',None),
 'activeFlow':('active','flow'),
 'activeJump':('active','jump'),
 'activePace':('active','pace'),
 'velocity':('speed','short'),
 'trendFlow':('body','flow'),
 'heatShort':('heat','short'),
 'paceShort':('pace','short'),
 'activeShort':('active','short')}
ALL=('r','w','manual',*SCHEMES)


def table(r,id_,y,base):
    k=32*r.astype('i8')+id_
    frequency=np.bincount(k,minlength=1024).reshape(32,32,1)
    actual=np.stack([np.bincount(k,weights=col,minlength=1024) for col in y.T],axis=1)
    return (actual.reshape(32,32,-1)+128*base)/ (frequency+128)


def decode(data,k,t):
    one,two=SCHEMES[k]
    raw=data['obs']
    tag=np.searchsorted(t[0],raw[...,INDEX[one]])
    if two is not None:
        tag=4*tag+np.searchsorted(t[1],raw[...,INDEX[two]])
    return tag


def fit(period):
    d=load_obs(period,'cal')
    base=calibration(d)
    y=d['y'].reshape(-1,len(EVENTS))
    r=d['codes'][:,:,1].ravel()
    cuts={}
    for key,(one,two) in SCHEMES.items():
        n=8 if two else 32
        edges=[np.quantile(d['obs'][:,:,INDEX[one]],np.arange(1,n)/n)]
        if two is not None:
            edges.append(np.quantile(d['obs'][:,:,INDEX[two]],np.arange(1,4)/4))
        cuts[key]=edges
        codes0=decode(d,key,edges).ravel()
        base[key]=table(r,codes0,y,base['r'][:,:1])
    return base,cuts


def evaluate(period):
    base,cuts=fit(period)
    d=load_obs(period,'test')
    r=d['codes'][:,:,1]
    with np.load(OUT/f'{period}-comparison.npz') as z:
        a=z['a']; idx=z['tix']
    selected=d['t']%3600==0
    summary=[]
    matched=[]
    for method in ALL:
        if method in ('r','w'):
            x=d['codes'][:,:,0]
        elif method=='manual':
            x=manual(d['obs'])
        else:
            x=decode(d,method,cuts[method])
        q=base[method][r,x]
        loss=(q-d['y'])**2
        summary.append(loss[:,selected].mean(0))
        matched.append(loss[a,idx[:,None]].mean(1))
    a=tags(d['obs'].reshape(-1,len(NAMES)))
    return np.stack(summary,axis=2),np.stack(matched,axis=2),idx,len(d['t']),int(a.any(1).sum())


def roll(months):
    items=[evaluate(p) for p in months]
    out={'tag_n':sum(item[4] for item in items),'total':sum(item[3] for item in items)*16}
    for name,slot in [('hourly',0),('matched',1)]:
        sizes=[len(v[0])*12 if slot==0 else v[3] for v in items]
        v=np.concatenate([p[slot] for p in items])
        z={'month':np.repeat(np.arange(len(items)),[len(p[slot]) for p in items]),
           'tix':np.concatenate([12*np.arange(len(p[0])) if slot==0 else p[2] for p in items])}
        draw=bootstrap(z,sizes)
        stats={}
        for j,task in enumerate(EVENTS):
            loss=v[:,j]
            original=draw(loss[:,1])
            values={}
            for k,method in enumerate(ALL):
                control=draw(loss[:,k])
                values[method]=dict(brier=loss[:,k].mean(),gain=100*(1-loss[:,1].mean()/loss[:,k].mean()),
                                    ci=ci(100*(1-safe_ratio(original,control))))
            print(name,task,*(round(values[k]['gain'],2) for k in ALL),flush=True)
            stats[task]=values
        out[name]=stats
    return out


if __name__=='__main__':
    out={}
    print(ALL,flush=True)
    for name,months in [('dec',['blind']),('annual',PERIODS)]:
        out[name]=roll(months)
        write(ROOT/'hand.json',out)
