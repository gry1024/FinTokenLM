"""Run the portable reader on archived folds and report paired intervals."""
from observe import *
from context.learn import producers
from compare import bootstrap, ci, safe_ratio
from conditional_table import panel, fit, evaluate


def run_fold(period, j):
    lex=vocab(period)
    spec=load(period)
    lo=interval(period,-2)
    hi=interval(period,0)
    d=panel((development(period,s) for s in producers(period)),lo,hi,300,lex,spec)
    model=fit(d,seed=61023+j)
    del d
    clients,start,end=definition(period,'client')
    x=evaluate((inputs(period,'client',s) for s in clients),start,end,lex,spec,model,seed=70023+j)
    keys=list(x['p'])
    p=np.stack([x['p'][k] for k in keys],axis=2)
    err=p-x['y'][:,:,None]
    loss=err**2
    count=np.stack([x['n'][k] for k in keys],axis=2)
    out=dict(keys=keys,loss=loss.mean(0),market=loss.mean(1),common=err.mean(0)**2,
             rows=x['y'].size,train=model['rows'],hours=len(x['t']),
             observed=float(x['y'].mean()),prob=p.mean(axis=(0,1)),
             large=(count>=128).sum(axis=(0,1)),empty=(count==0).sum(axis=(0,1)))
    print(period,out['rows'],out['train'],loss[:,:,keys.index('r+h+w')].mean(),flush=True)
    return out


def summarize(periods):
    v=[run_fold(period,j) for j,period in enumerate(periods)]
    keys=v[0]['keys']
    names=keys.index
    hours=[m['hours'] for m in v]
    z={'month':np.repeat(np.arange(len(v)),hours),
       'tix':np.concatenate([np.arange(n)*12 for n in hours])}
    draws={d:bootstrap(z,[n*12 for n in hours],days=d) for d in (3,7,14)}
    brier=np.vstack([m['loss'] for m in v])
    common=np.vstack([m['common'] for m in v])
    months=np.stack([m['loss'].mean(0) for m in v])
    assets=np.average(np.stack([m['market'] for m in v]),axis=0,weights=hours)
    data={}
    for j,key in enumerate(keys):
        info=dict(brier=brier[:,j].mean(),avg=np.average([m['prob'][j] for m in v],weights=hours),
                  empty=int(sum(m['empty'][j] for m in v)),large=int(sum(m['large'][j] for m in v)),
                  monthly=months[:,j].tolist())
        data[key]=info
    rows=sum(m['rows'] for m in v)
    stats={}
    def compare(main,base):
        i=names(main)
        j=names(base)
        pair=brier[:,j]-brier[:,i]
        share=common[:,j]-common[:,i]
        ref=brier[:,j].mean()
        d=draws[7]
        denom=d(brier[:,j])
        delta=pair.mean()
        won=(months[:,i]<months[:,j]).sum()
        outcome=(assets[:,i]<assets[:,j]).sum()
        gains={}
        for days,draw in draws.items():
            gains[str(days)]=ci(100*safe_ratio(draw(pair),draw(brier[:,j])))
        return dict(absolute=delta,absoluteCI=ci(d(pair)/len(pair)),relative=100*delta/ref,
                    interval=gains,months=int(won),assets=int(outcome),
                    common=100*share.mean()/ref,dispersion=100*(pair-share).mean()/ref,
                    dispersionCI=ci(100*safe_ratio(d(pair-share),denom)))
    for first in ('r+h+w','r+h+w.centered','r+w+h','r+h+vol'):
        for other in keys:
            if other==first:continue
            line=compare(first,other)
            stats[first+'/'+other]=line
            if first=='r+h+w' and (other in ['r+h','r+w+h'] or other.startswith('r+h+')):
                print(first,'vs',other,round(line['relative'],4),
                      np.round(line['interval']['7'],4),line['assets'],line['months'],flush=True)
    return dict(rows=rows,months=periods,hours=hours,train=[m['train'] for m in v],
                observed=np.average([m['observed'] for m in v],weights=hours),
                models=data,results=stats)


if __name__=='__main__':
    import resource
    results={}
    for key,periods in [('dec',['blind']),('annual',PERIODS)]:
        results[key]=summarize(periods)
        write(ROOT/'portable.json',results)
        print(key,'peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
