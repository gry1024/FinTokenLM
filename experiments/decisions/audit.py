"""Replay the three primary scheduling clocks from the compact CSV files."""
from collections import defaultdict
from itertools import groupby
from pathlib import Path
import argparse,csv,gzip,json,math


def rows(file):
    opening=gzip.open if file.suffix==".gz" else open
    with opening(file,"rt",encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)


def check(folder):
    keys=("T-W","T-IPD","T-X")
    clock=defaultdict(list)
    tickets=defaultdict(dict)
    for line in rows(folder/"clock.csv.gz"):
        clock[line["team"],line["model"]].append(line)
    totals={}
    for line in rows(folder/"tickets.csv.gz"):
        if line["mode"]=="reserve" and line["model"] in keys:
            item=(line["team"],int(line["start"]))
            tickets[line["model"]][item]=line
    for (team,model),data in clock.items():
        # The reference scores are archived separately from the post-cooldown candidate.
        prior={}
        first=int(data[0]["t"])//86400
        count=0
        for start,part in groupby(data,key=lambda r:int(r["t"])//21600*21600):
            entries=list(part)
            if start//86400>=first+28:
                bar=0.
                # Compute the acceptance limit at each hour from the 28 preceding
                # dates. The entire current shift remains outside the archive.
                last=[0.]*len(entries)
                for j in reversed(range(len(entries))):
                    t=int(entries[j]["t"])
                    pool=[prior[t-d*86400] for d in range(28,0,-1) if t-d*86400 in prior]
                    last[j]=bar
                    bar=sum(max(x,bar) for x in pool)/len(pool)
                for j,candidate in enumerate(entries):
                    if j+1==len(entries) or (candidate["market"] and float(candidate["score"])>=last[j]):
                        break
                ticket=tickets[model][team,start]
                if ((candidate["t"],candidate["market"])!=(ticket["issue"],ticket["market"])
                    or not math.isclose(last[j],float(ticket["reserve"]),abs_tol=1.e-12)):
                    raise ValueError((team,model,start,"clock mismatch"))
                if ticket["score"] and abs(float(ticket["score"])-float(candidate["score"]))>1e-10:
                    raise ValueError("candidate mismatch")
                count+=1
            for x in entries:
                prior[int(x["t"])]=float(x["high"])
        totals[team,model]=count
    for x in rows(folder/"performance.csv"):
        k=x["model"]
        if x["mode"]!="reserve" or k not in keys:
            continue
        data=tickets[k]
        seen=sum(n for (team,name),n in totals.items() if name==k)
        if seen!=len(data) or len(data)!=int(x["tickets"]):
            raise ValueError("missing booking")
        win={i for i,r in data.items() if r["lead"] and int(r["lead"])>20}
        if len(win)!=int(x["timely"]) or any((i in win)!=(r["status"]=="timely") for i,r in data.items()):
            raise ValueError("timely count")
        severe=sum(float(data[i]["ratio"])>2. for i in win)
        print(f"{k}: {len(data)} tickets, {len(win)} timely ({100*len(win)/len(data):.2f} per 100), "
              f"{severe} severe, {len(data)*15/60:g} staff-hours")
    for k in ("T-IPD","T-X"):
        a,b=tickets["T-W"],tickets[k]
        if set(a)!=set(b):
            raise ValueError("different shifts")
        success=lambda d:{i for i,r in d.items() if r["status"]=="timely"}
        new=success(a)-success(b)
        old=success(b)-success(a)
        print(f"T-W vs {k}: +{len(new)} / -{len(old)}, net {len(new)-len(old):+d}")


    if (folder/"paths.json").exists():
        d=json.loads((folder/"paths.json").read_text())
        for c in d["cases"]:
            for path in c["paths"]:
                v=path["history"][:]
                rolling=[]
                for row in path["rows"]:
                    v.append(row[1])
                    rolling.append(math.hypot(*v[-12:])/path["gate_bp"])
                    if abs(rolling[-1]-row[-1])>1e-6:
                        raise ValueError("five-minute path mismatch")
                if "event" in path["by"]:
                    lead=next(t for t,r in zip(d["minutes"],rolling) if r>1)
                    print(f'{c["tag"]}: {path["market"]} crossed at +{lead}min, '
                          f'settled at {rolling[-1]:.3f} times the limit')


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    check(p.parse_args().folder)
