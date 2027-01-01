"""Can a word add information after two scales of observed volatility?

Same trailing periods, per-event lookup and pseudo-count across controls.
Nested tables are diagnostic and share their calibration history. An independently sampled
label tests if a third tier wins simply through weaker shrinkage.
"""
from hand import *
from hand import fit, decode
from twins import manual, calibration

PRIMARY = ('velocity', 'heatShort', 'w')
EXTRA = ('w', 'velocity', 'heatShort', 'active', 'manual', 'shape', 'vol', 'ratio', 'shuffle')
SCALE = 128


def labels(d, cuts, seed):
    z=d['codes'].reshape(-1,d['codes'].shape[-1])
    x={name:z[:,j] for name,j in [('r',1),('w',0),('shape',2),('vol',5),('ratio',4)]}
    for k in ('velocity','heatShort','active'):
        x[k]=decode(d,k,cuts[k]).ravel().astype('u1')
    x['manual']=manual(d['obs']).ravel()
    x['shuffle']=np.random.default_rng(seed).integers(0, 32, size=x['w'].shape, dtype='u1')
    return x


def estimate(parent, key, y):
    # parent table [R, K, event], key = R*1024 + K*32 + L
    n=np.bincount(key,minlength=32**3)
    a=np.stack([np.bincount(key,weights=v,minlength=32**3) for v in y.T],axis=1)
    ref=np.repeat(parent.reshape(1024,-1),32,axis=0)
    return (a+SCALE*ref)/(n[:,None]+SCALE), n


def run_fold(period,cycle):
    cal,cuts=fit(period)
    a=load_obs(period,'cal')
    train=labels(a,cuts,61023+cycle)
    y=a['y'].reshape(-1,len(EVENTS))
    del a
    d=load_obs(period,'test')
    m=d['t']%3600==0
    t=d['t'][m]
    h={k:d[k][:,m] for k in ('obs','codes')}
    targets=d['y'][:,m]
    test=labels(h,cuts,70023+cycle)
    del d
    traces={}
    def add(k,p,n=None):
        values=p.reshape(targets.shape)
        loss=(values-targets)**2
        support=None if n is None else [int((n==0).sum()),int((n>=SCALE).sum()),int(n.size)]
        traces[k]=(loss.mean(0), loss[:,:,-1].mean(1), support)
    for first in PRIMARY:
        parent=cal[first]
        add(first,parent[test['r'],test[first]])
        left=1024*train['r'].astype(np.int32)+32*train[first].astype(np.int32)
        right=1024*test['r'].astype(np.int32)+32*test[first].astype(np.int32)
        for extra in EXTRA:
            if extra==first: continue
            table,n=estimate(parent,left+train[extra],y)
            idx=right+test[extra]
            add(first+'+'+extra,table[idx],n[idx])
    return traces,t


def analyze(series):
    results=[run_fold(p,j) for j,p in enumerate(series)]
    t=np.concatenate([m[1] for m in results])
    z={'month':np.repeat(np.arange(len(results)),[len(m[1]) for m in results]),
       'tix':np.concatenate([np.arange(len(m[1]))*12 for m in results])}
    draw=bootstrap(z,[len(m[1])*12 for m in results])
    def collect(k):
        y=np.concatenate([m[0][k][0] for m in results])
        return y,np.stack([m[0][k][1] for m in results]),draw(y[:,-1])
    data={k:collect(k) for k in results[0][0]}
    scores={}
    def compare(key,base):
        a,x,boot=data[key]
        b,y,ref=data[base]
        # Period and asset exclusions here are diagnostic. No tuning.
        d=(np.mean(y-x,axis=1)>0).sum()
        gain=100*(1-a.mean(axis=0)/b.mean(axis=0))
        aggregate=np.average(y-x,axis=0,weights=[len(q[1]) for q in results])
        return {'gain':dict(zip(EVENTS,gain.tolist())),'riskCI':ci(100*(1-safe_ratio(boot,ref))),
                'months':int(d),'markets':int((aggregate>0).sum())}
    for key,(x,asset,_) in data.items():
        k=key.split('+')[0]
        rec={'brier':dict(zip(EVENTS,x.mean(axis=0).tolist()))}
        if key!=k:
            rec['support']=np.sum([m[0][key][2] for m in results],axis=0).tolist()
            rec['vsParent']=compare(key,k)
            if k!='w':
                rec['vsAddedWord']=compare(key,k+'+w')
            if key.endswith('+w') or key.endswith('+velocity'):
                rec['vsShuffle']=compare(key,k+'+shuffle')
            print(key,round(rec['vsParent']['gain']['risk'],3),
                  np.round(rec['vsParent']['riskCI'],3),rec['vsParent']['months'],rec['vsParent']['markets'],flush=True)
        scores[key]=rec
    return {'hours':len(t),'rows':len(t)*16,'data':scores}


if __name__=='__main__':
    import resource
    report={}
    for key,series in [('dec',['blind']),('annual',PERIODS)]:
        report[key]=analyze(series)
        write(ROOT/'conditional.json',report)
        print(key,'max MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
