"""One paid ticket per team-shift. Resample synchronized days after final decisions."""
from collections import Counter
import numpy as np
from .policy import ARMS,MODES,HOUR,DAY,WORK,BUFFER

MAIN=("reserve","T-W")
TESTS=(("reserve","T-IPD"),("reserve","T-X"))
ALL=tuple((mode,arm) for mode in MODES for arm in ARMS)
COMPARATORS=tuple(k for k in ALL if k!=MAIN and (k[0]=="reserve" or k[1]=="T-W"))


def describe(tickets):
    n=len(tickets)
    counts=Counter(t.status for t in tickets)
    h=counts["timely"]
    u=counts["pending"]
    saved=[t.lead-WORK-BUFFER for t in tickets if t.status=="timely"]
    deadlines=[t.lead for t in tickets if t.lead is not None]
    spent=sum(t.issue<t.start+3*HOUR for t in tickets)
    valid=[x.score for x in tickets if x.score is not None and x.ratio is not None]
    return dict(tickets=n,staff_hours=n*WORK/60,checked=n-counts["routine"],
        **{k:counts[k] for k in ("timely","late","repeat","false","pending","routine")},
        events=sum(t.any_timely for t in tickets),possible=sum(t.any_timely>0 for t in tickets),
        severe_events=sum(t.strong_timely for t in tickets),
        severe_possible=sum(t.strong_timely>0 for t in tickets),
        severe=sum(t.status=="timely" and t.ratio>2 for t in tickets),
        per100=100*h/n,upper100=100*(h+u)/n,minutes_per_hit=n*WORK/h if h else None,
        median_left=float(np.median(saved)) if saved else None,
        median_lead=float(np.median(deadlines)) if deadlines else None,
        unused_30=sum(m>=30 for m in saved),before_mid=spent,mean_score=np.mean(valid).item() if valid else None)


def limits(group):
    n=len(group)
    hit=sum(r.status=="timely" for r in group)
    before=sum(r.top_before for r in group if r.status!="timely")
    after=sum(r.top_later for r in group if r.status!="timely")
    return dict(bookings=n,shifts_with_first=sum(r.any_timely>0 for r in group),
                rankable=sum(r.rankable for r in group),
                at_choice=sum(r.available_now for r in group),hit=hit,
                severe_shifts=sum(r.strong_timely>0 for r in group),
                severe_rankable=sum(r.rankable_strong for r in group),
                severe_hit=sum(r.status=="timely" and r.ratio>2 for r in group),
                before=before,after=after,
                both=sum(r.status!="timely" and r.top_before and r.top_later for r in group),
                per100=100*hit/n if n else None,
                mean_score=np.mean([r.score for r in group if r.score is not None]).item()
                           if any(r.score is not None for r in group) else None)


def differences(x,y):
    if len(x)!=len(y):
        raise ValueError("mismatched ticket panels")
    vals=np.zeros((len(x),8),dtype=int)
    for i,(a,b) in enumerate(zip(x,y)):
        assert (a.team,a.start)==(b.team,b.start)
        aa,bb=a.status=="timely",b.status=="timely"
        u,v=a.status=="pending",b.status=="pending"
        same=(a.market,a.issue)==(b.market,b.issue)
        vals[i]=(aa-bb,aa and not bb,bb and not aa,aa and bb and same,aa and bb and not same,
                 u and not (same and v),v and not (same and u),a.issue==b.issue)
    gain,added,lost,shared,swap,u,v,samet=map(int,vals.sum(0))
    n=len(x)
    return dict(tickets=n,delta=gain,added=added,lost=lost,same_case=shared,other_case=swap,
        same_hour=samet,pending_extra=u,pending_ref=v,
        delta100=100*gain/n,worst100=100*(gain-v)/n,best100=100*(gain+u)/n),vals[:,[0,5,6]]


def bands(data,span=28,reps=20000):
    """Input day × [bookings, delta, candidate-only unknown, reference-only unknown]."""
    rng=np.random.default_rng(319420+span)
    n=len(data)
    trials=[]
    for i in range(0,reps,256):
        k=min(256,reps-i)
        starts=rng.integers(n,size=(k,(n+span-1)//span))
        ix=((starts[:,:,None]+np.arange(span))%n).reshape(k,-1)[:,:n]
        count,net,u,v=data[ix].sum(1).T
        trials.append(100*np.stack((net,net-v,net+u),axis=1)/count[:,None])
    values=np.vstack(trials)
    a=.025/4.
    q=np.quantile(values,[a,.025,.975,1-a],axis=0)
    return {f"days{span}_"+key:float(value) for key,value in dict(
            low=q[1,0],high=q[2,0],low_four=q[0,0],high_four=q[3,0],
            low_unknown=q[0,1],high_unknown=q[3,2]).items()}


def tables(book,details):
    performance=[]
    opportunity=[]
    missed=[]
    for key in ALL:
        mode,arm=key
        performance.append(dict(mode=mode,model=arm,**describe(book[key])))
        for label,q in (("all",book[key]),("earlier",[r for r in book[key] if not r.deadline]),
                        ("last",[r for r in book[key] if r.deadline])):
            opportunity.append(dict(mode=mode,model=arm,when=label,**limits(q)))
        for tier in ("all","severe"):
            missed.append(dict(mode=mode,model=arm,tier=tier,
                    **{s:details[key][tier,s] for s in
                       ("deadline","hit","spent","routine_before","waited","cooldown","outranked")}))
    origin=np.array([x.start for x in book[MAIN]],dtype="i8")//DAY
    days=origin-origin.min()
    n=np.bincount(days)
    byday=[dict(day=str(np.datetime64(int(i+origin.min()),"D")),tickets=int(m))
           for i,m in enumerate(n)]
    for key in (MAIN,*COMPARATORS):
        label="_".join(key)
        totals=np.bincount(days,weights=[t.status=="timely" for t in book[key]])
        for i,row in enumerate(byday):
            row[label]=int(totals[i])
    comparisons=[]
    for key in COMPARATORS:
        result,diff=differences(book[MAIN],book[key])
        if key in TESTS:
            mass=np.column_stack([n]+[np.bincount(days,weights=x) for x in diff.T])
            for span in (28,7):
                result.update(bands(mass,span))
            for i,row in enumerate(byday):
                row[key[1]+"_extra_pending"]=int(mass[i,2])
                row[key[1]+"_ref_pending"]=int(mass[i,3])
        comparisons.append(dict(ref_mode=key[0],ref_model=key[1],**result))
    severe=[dict(team=t.team,start=t.start,issue=t.issue,market=t.market,selected=t.status,
                timely_severe=t.strong_timely,rankable=t.rankable_strong,
                caught=int(t.status=="timely" and t.ratio>2),chosen_ratio=t.ratio)
            for t in book[MAIN] if t.strong_timely]
    return dict(opportunity=opportunity,severe=severe,performance=performance,missed=missed,comparisons=comparisons,daily=byday)
