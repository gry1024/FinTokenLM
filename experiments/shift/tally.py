"""Economic accounting and matched day blocks, independent of model inference."""
from collections import Counter,defaultdict
import numpy as np
from .logic import CLASSES,PRIMARY

MODES=("desk","fixed")
SCOPES=("all","full","partial")
PAIRS=(PRIMARY,("T-W","T-K"),("T-W","T-X"),("T-XW","T-X"),("R+W","R"),("R+W","R+vol"))


def scope(row,key):
    return key=="all" or bool(row["full"])==(key=="full")


def coverage(team,month,d):
    """One row for every team-shift, even if no asset remains observable."""
    slots=d.t//21600
    valid=np.arange(len(slots))>=2
    known=np.isfinite(d.y) & d.visible
    for k in np.unique(slots):
        chosen=(slots==k)&valid
        hours=int((chosen&d.active).sum())
        active=int(d.visible[chosen].sum())
        paid=int(known[chosen].sum())
        yield dict(team=team,month=month,t=int(k*21600),full=int(d.full[chosen].any()),
            scheduled=int(chosen.sum()),hours=hours,visible=active,settled=paid,
            unresolved=active-paid,missing=int(16*chosen.sum()-active),
            calm=int(d.calm[chosen].sum()),first=int(d.first[chosen].sum()),
            strong=int((d.first[chosen]&(d.y[chosen]>2.)).sum()))


def tally(issues,denom,cost=1.,benefit=10.):
    outcomes=Counter(x["outcome"] for x in issues)
    n=len(issues); k=outcomes["hit"]; u=outcomes["pending"]
    minutes=[int(r["lead"]) for r in issues if r["outcome"]=="hit"]
    value=benefit*k-cost*n
    scale=24/denom["hours"] if denom["hours"] else None
    return dict(**denom,checks=n,**{s:outcomes[s] for s in CLASSES},
        over2=sum(float(x["y"])>2 for x in issues if x["outcome"]=="hit"),
        median_lead=float(np.median(minutes)) if minutes else None,
        time15=sum(a>=20 for a in minutes),per100=100*k/n if n else None,
        recall=k/denom["first"] if denom["first"] else None,
        break_even=cost*n/k if k else None,benefit=benefit,cost=cost,
        net=value,upper=value+u*benefit,per24=value*scale if scale else None,
        upper24=(value+u*benefit)*scale if scale else None,
        net5=cost*(5*k-n),net20=cost*(20*k-n))


def compare(x,y,cost=1.,benefit=10.):
    def keys(rows,status):
        return {(r["t"],r["market"]) for r in rows if r["outcome"]==status}
    a,b=keys(x,"hit"),keys(y,"hit")
    u,v=keys(x,"pending"),keys(y,"pending")
    change=benefit*(len(a)-len(b))-cost*(len(x)-len(y))
    return dict(checks=len(x)-len(y),delta=len(a)-len(b),extra=len(a-b),
        missed=len(b-a),shared=len(a&b),both_pending=len(u&v),
        extra_pending=len(u-v),ref_pending=len(v-u),
        net=change,lower=change-benefit*len(v-u),upper=change+benefit*len(u-v))


def all_tables(shifts,alerts,models,cost=1.,benefit=10.):
    metrics=[];pairs=[]
    teams=sorted(set(r["team"] for r in shifts))
    for team in ["pooled",*teams]:
        part=lambda r:team=="pooled" or team==r["team"]
        pool=[r for r in shifts if part(r)]
        base=[r for r in alerts if part(r)]
        for key in SCOPES:
            denom={field:sum(x[field] for x in pool if scope(x,key)) for field in
                   ("scheduled","hours","visible","settled","unresolved","missing","first","strong")}
            by=defaultdict(list)
            for r in base:
                if scope(r,key):
                    by[r["mode"],r["model"]].append(r)
            for mode in MODES:
                label=dict(team=team,scope=key,mode=mode)
                for name in [*models,*(["prev"] if mode=="fixed" else [])]:
                    row=tally(by[mode,name],denom,cost,benefit)
                    metrics.append(dict(**label,model=name,**row))
                for a,b in PAIRS:
                    m=compare(by[mode,a],by[mode,b],cost,benefit)
                    for column in ("net","lower","upper"):
                        m[column+"24"]=24*m[column]/denom["hours"] if denom["hours"] else None
                    pairs.append(dict(**label,candidate=a,reference=b,hours=denom["hours"],**m))
    return metrics,pairs


def daily(shifts,alerts,cost=1.,benefit=10.):
    """Sum entire synchronized teams before resampling any calendar dates."""
    groups=defaultdict(list)
    hours=Counter()
    for r in shifts:
        hours[int(r["t"])//86400]+=int(r["hours"])
    for x in alerts:
        if x["mode"]=="desk" and x["model"] in PRIMARY:
            groups[int(x["t"])//86400,x["model"]].append(x)
    days=[]
    for day in range(min(hours),max(hours)+1):
        a,b=[groups[day,k] for k in PRIMARY]
        row=dict(day=str(np.datetime64(day,"D")),hours=hours[day],n_w=len(a),n_base=len(b),
                hit_w=sum(r["outcome"]=="hit" for r in a),hit_base=sum(r["outcome"]=="hit" for r in b),
                **compare(a,b,cost,benefit))
        days.append(row)
    return days


def interval(days,span=7,reps=20000):
    """Circular bootstrap of precomputed shift outcomes. No re-optimization."""
    raw=np.array([[r[k] for k in ("hours","net","lower","upper")] for r in days],float)
    n=len(raw)
    rng=np.random.default_rng(76331+span)
    samples=[]
    for i in range(0,reps,256):
        size=min(256,reps-i)
        starts=rng.integers(n,size=(size,(n+span-1)//span))
        ix=((starts[:,:,None]+np.arange(span))%n).reshape(size,-1)[:,:n]
        total=raw[ix].sum(1)
        total=total[total[:,0]>0]
        samples.append(24*total[:,1:]/total[:,:1])
    scores=np.vstack(samples)
    if not len(scores):
        return {}
    qs=np.quantile(scores,[.0125,.025,.975,.9875],axis=0)
    return dict(draws=len(scores),span=span,seed=76331+span,
                ci95=qs[[1,2],0].tolist(),two_groups=qs[[0,3],0].tolist(),
                unknown_envelope=[float(qs[0,1]),float(qs[3,2])])
