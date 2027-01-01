"""Small embedding for the course demonstration."""
from common import OUT,readcsv,savefile,json


def number(v):
    if not v:
        return None
    try:
        return int(v)
    except ValueError:
        try:
            return round(float(v),8)
        except ValueError:
            return v


def load(name):
    return json.loads((OUT/name).read_text())


def indexed(name):
    return {r["arm"]:{k:number(v) for k,v in r.items() if k!="arm"} for r in readcsv(name)}


def build():
    panel={}
    for r in readcsv("scores.csv"):
        group=r.pop("group"); name=r.pop("arm")
        here=panel.setdefault(group,dict(n=int(r["n"]),events=int(r["events"]),models={}))
        here["models"][name]={k:number(v) for k,v in r.items() if v and k not in ("n","events","assets","p")}
    archive=readcsv("archive.csv")
    upstream={key:round(sum(int(x[key]) for x in archive)/len(archive),2) for key in ("zip1m","zip1s","npz15")}
    view=dict(version=1,unit="bytes per symbol-day",assets=16,days=30,header=64,rows=288,
             sizes=indexed("sizes.csv"),costs=indexed("costs.csv"),speed=indexed("speed.csv"),
             gzip=indexed("gzip.csv"),cpu=load("machine.json"),accuracy=panel,reader=load("browser.json"),source=upstream,
             demo=load("example.json"))
    example=next(x for x in readcsv("example.csv") if x["utc"]=="2026-12-15T12:00")
    view["demo"]["row"]={k:number(v) for k,v in example.items()}
    savefile("summary.json",view)
    print("summary.json",(OUT/"summary.json").stat().st_size)


if __name__=="__main__":
    build()

