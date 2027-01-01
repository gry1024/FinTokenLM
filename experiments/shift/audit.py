"""Cost sensitivity and queue accounting from exported team shifts and alerts.

No model or third-party imports. Changing costs never re-optimizes the schedule.
"""
from collections import Counter
from pathlib import Path
import argparse,csv,gzip,math


def rows(folder,name):
    path=folder/name
    read=gzip.open if path.suffix==".gz" else open
    with read(path,"rt",encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)


def audit(folder,mode="desk",scope="all",cost=1.,benefit=10.):
    if not (math.isfinite(cost) and cost>0 and math.isfinite(benefit) and benefit>=0):
        raise ValueError("need positive cost and nonnegative finite benefit")
    selected=lambda r:scope=="all" or (scope=="full")==(r["full"]=="1")
    shifts={(r["team"],int(r["t"])):r for r in rows(folder,"teams.csv")}
    hours=sum(int(r["hours"]) for r in shifts.values() if selected(r))
    tail={(r["team"],int(r["t"]),r["market"]) for r in rows(folder,"pending.csv")}
    if len(tail)!=sum(int(r["unresolved"]) for r in shifts.values()):
        raise ValueError("tail count differs from coverage")
    counters=Counter()
    memory={}
    checked=set()
    totals=Counter()
    hits=Counter()
    unresolved={"T-W":set(),"T-IPD":set()}
    for r in rows(folder,"alerts.csv.gz"):
        if r["mode"]!=mode:
            continue
        q,t,who,key=r["team"],int(r["t"]),r["market"],r["model"]
        h=t//21600*21600
        if (q,t,key) in checked or counters[q,h,key]>=2 or (mode=="fixed" and t%10800):
            raise ValueError("queue capacity or fixed clock")
        if t-memory.get((q,who,key),-10**12)<10800:
            raise ValueError("cooldown")
        if mode=="desk" and float(r["score"])<.10:
            raise ValueError("score below operational threshold")
        if int(r["before"])!=2-counters[q,h,key] or shifts[q,h]["full"]!=r["full"]:
            raise ValueError("incorrect remaining slots or cohort scope")
        missing=(q,t,who) in tail
        if missing!=(r["outcome"]=="pending") or missing!=(r["y"]==""):
            raise ValueError("unsettled task was removed or filled")
        checked.add((q,t,key))
        memory[q,who,key]=t
        counters[q,h,key]+=1
        if not selected(r):
            continue
        totals[key]+=1
        hits[key]+=int(r["outcome"]=="hit")
        if missing:
            unresolved.setdefault(key,set()).add((q,t,who))
    score=lambda k:benefit*hits[k]-cost*totals[k]
    print(f"{mode} {scope} | {hours} team-hours | benefit {benefit:g} | cost {cost:g}")
    print("model    checks hits pending     low    high    break-even")
    for r in rows(folder,"value.csv"):
        if (r["team"],r["scope"],r["mode"])!=("pooled",scope,mode):
            continue
        k=r["model"]
        u=len(unresolved.get(k,()))
        comparison=(hours,totals[k],hits[k],u)
        if comparison!=tuple(int(r[x]) for x in ("hours","checks","hit","pending")):
            raise ValueError(f"tally mismatch for {k}")
        cutoff=f"{cost*totals[k]/hits[k]:8.3f}" if hits[k] else "     n/a"
        print(f"{k:<9}{totals[k]:5} {hits[k]:4} {u:7} {score(k):7.2f} {score(k)+benefit*u:7.2f} {cutoff}")
    a,b="T-W","T-IPD"
    net=score(a)-score(b)
    low=net-benefit*len(unresolved[b]-unresolved[a])
    high=net+benefit*len(unresolved[a]-unresolved[b])
    if hours:
        print(f"T-W vs T-IPD | {24*net/hours:+.4f} per 24 team-hours, unresolved bounds "
              f"[{24*low/hours:+.4f}, {24*high/hours:+.4f}]")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("--mode",choices=("desk","fixed"),default="desk")
    cli.add_argument("--scope",choices=("all","full","partial"),default="all")
    cli.add_argument("--cost",type=float,default=1.)
    cli.add_argument("--benefit",type=float,default=10.)
    x=cli.parse_args()
    audit(x.folder,x.mode,x.scope,x.cost,x.benefit)
