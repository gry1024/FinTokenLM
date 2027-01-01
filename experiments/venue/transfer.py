"""Direct transfer under a fixed physical threshold, with no Bybit fitting."""
from venue_data import *
from study.stats import paired, holm, calibration

WORDS=('w','shape','vol','ratio','risk','manual','active')
METHODS=('r','r+h',*('r+'+k for k in WORDS),*('r+h+'+k for k in WORDS))
PRIOR=128


def labels(d, cuts):
    loc={k:np.searchsorted(cuts[k],d[k]) for k in Q}
    return dict(**{k:d[k].astype('i4') for k in CATEGORICAL},
                h=4*loc['speed']+loc['short'],active=loc['activity'])


def encode(z,key):
    a=z['r'].astype('i4')
    for k in key.split('+')[1:]:
        a=32*a+z[k]
    return a


def fit(source, gate=1.):
    """gate is the recipient's absolute threshold divided by its feature scale."""
    y=(source['future']>gate).ravel()
    prob={}
    counts={}
    for key in METHODS:
        k=encode(source,key).ravel()
        n=32**(1+key.count('+'))
        sample=np.bincount(k,minlength=n)
        positive=np.bincount(k,weights=y,minlength=n)
        if key=='r':
            p=np.where(sample>0,positive/sample.clip(min=1),y.mean())
        else:
            prev=prob[key.rsplit('+',1)[0]]
            p=(positive+PRIOR*np.repeat(prev,32))/(sample+PRIOR)
        prob[key],counts[key]=p,sample
    return prob,counts


def predict(models, own, other):
    primary={}
    support={}
    for key in METHODS:
        def lookup(d, field):
            ix=encode(d,key)
            return np.stack([model[field][key][pos] for model,pos in zip(models,ix)])
        primary[key]=lookup(own,0).T
        support[key]=lookup(own,1).T
        word=key.split('+')[-1]
        if word in WORDS:
            primary['sent.'+key]=lookup({**own,word:other[word]},0).T
    return primary,support


def compare(scores,ref,clock):
    delta=paired(scores,ref,clock,blocks=(24,72,168))
    days=clock//86400
    difference=ref-scores
    omitted=[]
    for day in np.unique(days):
        keep=days!=day
        omitted.append(100*np.nansum(difference[keep])/np.nansum(ref[keep]))
    delta.update(dayLOO=[min(omitted),max(omitted)],
                 days=int(sum(np.nansum(difference[days==d])>0 for d in np.unique(days))),
                 perMarket=100*np.nansum(difference,axis=0)/np.nansum(ref,axis=0))
    return delta


def assess(t,valid,actual,own,other,support):
    y=(actual>1.0)
    p=dict(own)
    for k in METHODS:
        p['remote.'+k]=other[k]
        p['half.'+k]=(own[k]+other[k])*.5
    keep=lambda z:np.where(valid,z,np.nan)
    masked={k:keep((u-y)**2) for k,u in p.items()}
    models={}
    for key,z in p.items():
        safe=z.clip(1.e-6,1-1.e-6)
        nll=keep(-np.where(y,np.log(safe),np.log1p(-safe)))
        rec=dict(brier=np.nanmean(masked[key]),expected=z[valid].mean(),nll=np.nanmean(nll),
                 byMarket=np.nanmean(masked[key],axis=0),ece=calibration(z[valid],y[valid].astype(int)*2)['ece'])
        if key in support:
            rec.update(empty=int(((support[key]==0)&valid).sum()),
                       sparse=int(((support[key]<PRIOR)&valid).sum()))
        models[key]=rec
    comparisons=[('r+w',k) for k in ('r','r+shape','r+vol','r+ratio','r+risk','r+manual','r+active','r+h')]
    comparisons.extend(('r+h+w',k) for k in ('r+h','r+h+shape','r+h+vol','r+h+ratio','r+h+risk'))
    for prefix in ('r','r+h'):
        word=prefix+'+w'
        comparisons += [('sent.'+word,prefix),('sent.'+word,word),
                        ('sent.'+word,'sent.'+prefix+'+shape'),('sent.'+word,'sent.'+prefix+'+vol'),
                        ('remote.'+word,word),('remote.'+word,'remote.'+prefix),
                        ('half.'+word,word),('half.'+word,'half.'+prefix),
                        ('half.'+word,'half.'+prefix+'+vol'),('half.'+word,'half.'+prefix+'+shape')]
    pairs={}
    for a,b in comparisons:
        out=compare(masked[a],masked[b],t)
        out['omitStart']=100*(1-np.nanmean(masked[a][1:])/np.nanmean(masked[b][1:]))
        pairs[a+'/'+b]=out
    main=[pairs[k] for k in ('r+w/r','r+w/r+shape','r+w/r+vol')]
    for q,v in zip(main,holm([k['blocks']['168']['p'] for k in main])):
        q['holm']=v
    return dict(n=int(valid.sum()),positive=int(y[valid].sum()),frequency=y[valid].mean(),
                observed=np.nanmean(keep(y),axis=0),models=models,pairs=pairs)


def run():
    fields=[*CATEGORICAL,*Q,'future']
    training=read('train',fields)
    cuts={k:np.quantile(training[k],np.arange(1,n)/n) for k,n in Q.items()}
    z={**labels(training,cuts),'future':training['future']}
    del training
    primary=fit(z.copy())
    d={k:read(k,fields+['unit','t','valid','actual']) for k in ROUTES}
    bn=d['exchange']
    ref=bn['t'][::12]
    active=bn['valid'][:,::12].T
    def extract(row):
        return {k:z[:,::12] for k,z in labels(row,cuts).items()}
    control=extract(bn)
    prob={}
    sizes={}
    for scheme,market in d.items():
        gate=bn['unit'][:,0]/market['unit'][:,0]
        models=[primary if ratio==1. else fit(z.copy(),ratio) for ratio in gate]
        own=extract(market)
        other=extract(d['same']) if scheme=='exchange' else control
        prob[scheme],sizes[scheme]=predict(models,own,other)
    report={}
    for scheme in ROUTES:
        domestic=d[scheme]
        remote='same' if scheme=='exchange' else 'exchange'
        actual=domestic['actual'][:,::12].T
        assert np.array_equal(actual>1,(bn if scheme=='exchange' else d['same'])['actual'][:,::12].T>1)
        rec=assess(ref,active,actual,prob[scheme],prob[remote],sizes[scheme])
        report[scheme]=rec
        np.savez(OUT/f'pred-{scheme}.npz',t=ref,valid=active,actual=actual,**prob[scheme])
        print(scheme,rec['n'],rec['positive'],rec['models']['r+w']['brier'],flush=True)
        for k,q in rec['pairs'].items():
            if k.startswith(('r+w/','r+h+w/')) or k in ('sent.r+w/r','sent.r+w/r+w','half.r+w/r+w'):
                print(k,round(q['percent'],3),np.round(q['blocks']['168']['percent'],3),q['wins'],flush=True)
    save(ROOT/'transfer.json',dict(assets=SYMS,summary=report))


if __name__=='__main__':
    import resource
    run()
    print('peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
