"""Post-hoc descriptive accounting only, after opening the 32-market sample."""
import argparse,csv,gzip
from collections import Counter
from pathlib import Path


def describe(folder):
    main={}
    out=[]
    with gzip.open(folder/"tickets.csv.gz","rt",encoding="utf8",newline="") as stream:
        for r in csv.DictReader(stream):
            if r["mode"]!="reserve":
                continue
            label=r["model"]
            i=r["team"],r["start"]
            if label=="T-W":
                main[i]=r
                continue
            if label not in ("T-IPD","T-X"):
                continue
            a=main[i]
            key=("same" if a["issue"]==r["issue"] else
                 "W earlier" if int(a["issue"])<int(r["issue"]) else "W later")
            both=a["status"]=="timely",r["status"]=="timely"
            out.append((label,key,a["market"]==r["market"],both))
    rows=[]
    for label in ("T-IPD","T-X"):
        for t in ("same","W earlier","W later"):
            for same in (True,False):
                c=Counter(x[3] for x in out if x[:3]==(label,t,same))
                left=c[True,False]
                right=c[False,True]
                rows.append(dict(ref=label,issued=t,same_market=int(same),booked=sum(c.values()),
                                 added=left,lost=right,delta=left-right,both=c[True,True]))
    with (folder/"timing.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    describe(cli.parse_args().folder)
