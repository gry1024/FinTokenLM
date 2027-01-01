"""Proper scores, CDF-distance accounting, causal cohorts and paired intervals."""
import numpy as np

def diversity(z):
    """Half the mean distance over all ordered pairs of sorted draws."""
    m=z.shape[1]
    return z @ ((2*np.arange(m)+1-m)/float(m*m))

def scores(x,y):
    """For equally weighted draws, E|X-y| - E|X-X'|/2."""
    s=np.sort(x,axis=1)
    return np.abs(s-y[:,None]).mean(1)-diversity(s)

def account(x,g,y):
    """Exact identity in the finite forecast and finite reference distributions.

    F is the archived forecast, G decodes the observed future IDs independently
    within each intensity bin. All arguments have the same physical units.
    """
    n,m=x.shape[1],g.shape[1]
    x=np.sort(np.asarray(x,float),axis=1)
    g=np.sort(np.asarray(g,float),axis=1)
    fx=diversity(x)
    fg=diversity(g)
    union=diversity(np.sort(np.concatenate((x,g),axis=1),axis=1))
    dist=(union*(n+m)**2-fx*n*n-fg*m*m)/(n*m)-fx-fg
    full=np.abs(x-y[:,None]).mean(1)-fx
    oracle=np.abs(g-y[:,None]).mean(1)-fg
    return full,dist,oracle,full-dist-oracle

def crossed(p,g,label):
    return (p-label)**2,(p-g)**2,(g-label)**2,2*(p-g)*(g-label)

def decision(p,label,cut=.1,loss=10):
    alert=p>=cut
    positive=label.astype(bool)
    tp=alert&positive; fp=alert&~positive
    miss=positive&~alert
    costs=alert.astype(int)+loss*miss
    return dict(flag=alert,tp=tp,fp=fp,fn=miss,cost=costs)

def avg(x):
    return float(np.mean(x)) if len(x) else None

def rate(a,b):
    return float(a/b) if b else None

def summary(p,label,cut=.1,loss=10):
    d=decision(p,label,cut,loss)
    tp,fp,fn=(int(d[k].sum()) for k in ("tp","fp","fn"))
    n=len(label); hits=int(label.sum())
    return dict(n=n,hits=hits,prevalence=avg(label),predicted=avg(p),
        brier=avg((p-label)**2),alerts=tp+fp,tp=tp,fp=fp,fn=fn,
        precision=rate(tp,tp+fp),recall=rate(tp,hits),false_rate=rate(fp,n-hits),
        cost=int(d["cost"].sum()),per1000=rate(1000*d["cost"].sum(),n),
        no_alert_cost=hits*loss,always_cost=n)

def cohorts(old,now):
    a=old>1
    b=now>1
    return {"all":np.ones_like(a),"below":~b,"above":b,"quiet":~a & ~b,
            "fresh":~a & b,"elevated":a & b,"cooled":a & ~b}

def cells(now,y,share):
    pre=now>1
    hit=y>1
    return dict(calm=~pre & ~hit,concentrated=~pre & hit & (share>=.5),
                dispersed=~pre & hit & (share<.5),persist=pre & hit,decay=pre & ~hit)

def draw_day_counts(days,span,reps):
    """Synchronous circular moving blocks. One row of counts for each resample."""
    rng=np.random.default_rng(48371+span)
    starts=rng.integers(days,size=(reps,(days+span-1)//span))
    ids=((starts[...,None]+np.arange(span))%days).reshape(reps,-1)[:,:days]
    counts=np.zeros((reps,days),dtype=np.float64)
    np.add.at(counts,(np.arange(reps)[:,None],ids),1)
    return counts

def intervals(day,values,valid,days=30,reps=5000):
    """A paired contrast per observation, then all markets move with the day."""
    d=day[valid].astype(int)
    n=np.bincount(d,minlength=days).astype(float)
    v=np.bincount(d,weights=values[valid],minlength=days)
    mu=rate(v.sum(),n.sum())
    result=dict(delta=mu,days_present=int((n>0).sum()))
    for span in (3,7):
        weights=draw_day_counts(days,span,reps)
        size=weights@n
        sims=(weights@v)[size>0]/size[size>0]
        if len(sims):
            lo,hi=np.quantile(sims,[.025,.975])
            result.update({f"lo_{span}d":float(lo),f"hi_{span}d":float(hi)})
    nleave=n.sum()-n
    if (nleave>0).any():
        vleave=(v.sum()-v)[nleave>0]/nleave[nleave>0]
        result.update(loo_min=float(vleave.min()),loo_max=float(vleave.max()))
    return result
