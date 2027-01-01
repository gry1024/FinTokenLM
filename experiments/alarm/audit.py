"""Re-run the two primary dispatches from a small human-readable candidate log.

Requires only the Python standard library. This checks the scheduling and
summary, conditional on the archived qualifying rows and outcome labels.
"""
from pathlib import Path
from collections import Counter
from datetime import datetime, timedelta
from itertools import groupby
import csv

ROOT=Path(__file__).resolve().parents[2]/"results"


def read(name,sample):
    with (ROOT/name).open(encoding="utf8",newline="") as f:
        return [r for r in csv.DictReader(f) if r["sample"]==sample]


def check(question,answer):
    if question!=answer:
        raise ValueError(f"reconstructed {question} vs saved {answer}")


def replay(log,arm):
    cooldown={}
    booked=Counter()
    visits=Counter()
    hits=set()
    for stamp,items in groupby(log,key=lambda r:r["utc"]):
        group=list(items)
        t=datetime.strptime(stamp,"%Y-%m-%d %H:%M")
        shift=(t.date(),t.hour//6)
        left=2-booked[shift]
        # Historical outcomes do not enter the ranking or queue.
        available={r["market"]:float(r[arm+"_p"]) for r in group
                   if float(r[arm+"_p"])>=.10 and t>=cooldown.get(r["market"],t)}
        pick=min(available,key=lambda k:(-available[k],k)) if available and left else ""
        if pick:
            visits[str(t.date())]+=1
            booked[shift]+=1
            cooldown[pick]=t+timedelta(hours=3)
        for r in group:
            check(left,int(r[arm+"_slots"]))
            check(pick,r[arm+"_picked"])
            check(pick==r["market"],r[arm+"_action"]=="reviewed")
            if pick==r["market"] and r["new"]=="1":
                hits.add((stamp,pick))
    return visits,hits


def audit(sample):
    log=read("log.csv",sample)
    days=read("daily.csv",sample)
    summary=read("decisions.csv",sample)
    check(sum(int(r["new"]) for r in log),sum(int(r["clean"]) for r in days))
    captures=[]
    for arm in ("T-W","T-IPD"):
        visits,hits=replay(log,arm)
        captures.append(hits)
        by_day=Counter(k[0][:10] for k in hits)
        for d in days:
            check(visits[d["day"]],int(d[arm+"_n"]))
            check(by_day[d["day"]],int(d[arm+"_h"]))
        row=next(r for r in summary if r["policy"]=="desk" and r["model"]==arm)
        n=sum(visits.values())
        score=10*len(hits)-n
        check(score,int(row["gain10"]))
        print(f"{sample} {arm}: {n} reviews, {len(hits)} onsets, score {score}")
    a,b=captures
    effect=next(r for r in read("effects.csv",sample)
                if r["candidate"]=="T-W" and r["reference"]=="T-IPD")
    check(len(a-b),int(effect["extra"]))
    check(len(b-a),int(effect["missed"]))
    print(f"added {len(a-b)}, lost {len(b-a)}, shared {len(a&b)}")


if __name__=="__main__":
    for group in ("history","blind"):
        audit(group)
