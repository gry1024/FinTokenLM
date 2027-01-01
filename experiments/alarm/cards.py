"""Audit panels and predesignated case records. All time displays are UTC."""
import numpy as np
from desk import NAMES, PAIRS, MODELS, dispatch


def time_label(x):
    return str(np.datetime64(int(x),"s"))[:16].replace("T"," ")


def point(value):
    return round(float(value),7) if np.isfinite(value) else None


def vector(values):
    return [point(x) for x in values]


def choice(d,assets,i):
    j=np.flatnonzero(d.reason[i]==6)
    return str(assets[j[0]]) if len(j) else None


def examples(data,primary):
    names=data["assets"]
    t=data["t"]
    c=data["chain"]
    calls={k:v.called for k,v in primary.items()}
    yes=calls["T-W"]
    no=calls["T-IPD"]
    rows=[]
    for tag,cond in [("added",yes&~no),("missed",~yes&no),("both_missed",~yes&~no)]:
        cases=np.argwhere(cond&c.clean)
        if not len(cases):
            continue
        def order(pair):
            i,j=pair
            size=-c.y[i,j] if tag=="both_missed" else 0
            return size,t[i],names[j]
        i,j=min(cases,key=order)
        signals={}
        for k,d in primary.items():
            rival=choice(d,names,i)
            probes=np.flatnonzero(d.reason[i]==6)
            signals[k]=dict(p=point(data["p"][k][i,j]),action=NAMES[d.reason[i,j]],
                slots=int(d.left[i]),picked=rival,
                picked_p=point(data["p"][k][i,probes[0]]) if len(probes) else None)
        log=[]
        for h in range(i-2,i+1):
            line=dict(utc=time_label(t[h]),window_end=time_label(t[h]+3900),
                      settled_at_issue=bool(t[h]+3900<=t[i]),
                      y=point(c.y[h,j]),eligible=bool(c.calm[h,j]))
            for k in ("T-W","T-IPD"):
                line[k]=dict(p=point(data["p"][k][h,j]),picked=choice(primary[k],names,h),
                             slots=int(primary[k].left[h]))
            log.append(line)
        rows.append(dict(tag=tag,asset=str(names[j]),origin=int(t[i]),utc=time_label(t[i]),
              start=time_label(t[i]+300),end=time_label(t[i]+3900),ratio=point(c.y[i,j]),
              crossing=time_label(t[i]+60*c.lead[i,j]),lead=int(c.lead[i,j]),
              history=vector(data["history"][i,j]),follow=vector(data["follow"][i,j]),
              cumulative=vector(data["cumulative"][i,j]),signals=signals,log=log))
    return rows


def substitutions(data,primary):
    c=data["chain"]
    p=data["p"]
    result=[]
    for a,b in PAIRS:
        record=dict(candidate=a,reference=b)
        def replay(x,y):
            d=primary[x] if x==y else dispatch(data["t"],data["assets"],p[x],c.calm,priority=p[y])
            picked=d.called
            n=int(picked.sum())
            h=int((picked&c.clean).sum())
            return np.array([n,h,10*h-n])
        aa,ab,ba,bb=(replay(x,y) for x,y in ((a,a),(a,b),(b,a),(b,b)))
        threshold=(aa-ba+ab-bb)/2
        rank=(aa-ab+ba-bb)/2
        for name,cols in (("aa",aa),("ab",ab),("ba",ba),("bb",bb),
                          ("gate",threshold),("rank",rank)):
            for metric,x in zip(("checks","hits","net"),cols):
                record[name+"_"+metric]=float(x)
        result.append(record)
    return result


def tail(data,primary):
    c=data["chain"]
    severe=c.clean&(c.y>2)
    result=[]
    for k,d in primary.items():
        p=data["p"][k]
        row=dict(model=k,severe=int(severe.sum()),ordinary=int((c.clean&~severe).sum()),
              avg_severe=p[severe].mean(),avg_ordinary=p[c.clean&~severe].mean())
        row.update({key:int((severe&(d.reason==i)).sum()) for i,key in enumerate(NAMES)})
        result.append(row)
    return result


def crowding(data):
    c=data["chain"]
    n=c.clean.sum(1)
    group=data["t"]//21600
    buckets,ix=np.unique(group[c.available[:,0]],return_inverse=True)
    times=np.bincount(ix,weights=(n[c.available[:,0]]>0).astype(int))
    return dict(shifts=len(buckets),overfull=int((times>2).sum()),
        events=int(n.sum()),simultaneous=int(n[n>1].sum()),
        affected_hours=int((n>0).sum()),same_hour_max=int(n.max()),
        shift_bound=int(np.minimum(2,times).sum()))


def log_calls(data,primary):
    """All calm candidates scoring 10% on either model, plus every clean onset."""
    c=data["chain"]
    names=data["assets"]
    prob=data["p"]
    use=("T-W","T-IPD")
    included=c.clean | (c.calm & ((prob["T-W"]>=.10)|(prob["T-IPD"]>=.10)))
    for i,j in np.argwhere(included):
        record=dict(utc=time_label(data["t"][i]),market=str(names[j]),ratio=point(c.y[i,j]),
                    new=int(c.clean[i,j]),lead=int(c.lead[i,j]) if c.clean[i,j] else None)
        for k in use:
            d=primary[k]
            record.update({k+"_p":float(prob[k][i,j]),k+"_slots":int(d.left[i]),
                    k+"_action":NAMES[d.reason[i,j]],k+"_picked":choice(d,names,i)})
        yield record


def cooldown(data,primary):
    from desk import Rule,summary
    c=data["chain"]
    result=[]
    for name,d in primary.items():
        free=dispatch(data["t"],data["assets"],data["p"][name],c.calm,Rule(cooldown_h=0))
        base=summary(c,d)
        other=summary(c,free)
        paid=d.called
        # c.clean excludes the first two observations after each break.
        last=int((c.clean[1:]&paid[:-1]).sum())
        before=int((c.clean[2:]&paid[:-2]).sum())
        row=dict(model=name,one_hour_early=last,two_hours_early=before,
                 one_or_two_if_ignored=int(((c.clean&~paid)[2:]&(paid[1:-1]|paid[:-2])).sum()))
        for k in ("checks","clean","repeat","late","false","gain10","over2"):
            row["main_"+k]=base[k]
            row["free_"+k]=other[k]
        row["new"]=int((c.clean&free.called&~paid).sum())
        row["lost"]=int((c.clean&~free.called&paid).sum())
        result.append(row)
    return result
