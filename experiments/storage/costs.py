"""Total bytes for installed versus first-use readers, including rollovers."""
from common import FIELD,CACHE,LEX,MONTHS,SEEDS,SAME,V1,readcsv,savecsv,savefile,np
import hashlib,gzip,math

def assets(period,arm):
    folder=LEX.parent if period=="blind" else CACHE/f"walk/{period}/sequence"
    extras=CACHE/f"same_price/{period}"
    folder2=extras if arm in SAME else folder
    nets=[(folder2/f"{arm}-{s}.pt").stat().st_size for s in SEEDS]
    lex=(folder/"lexicon.npz").stat().st_size
    sender=((CACHE/f"combination/{period}/{arm}.npz").stat().st_size if arm in SAME else 0)
    return dict(period=period,arm=arm,weights=sum(nets),lexicon=lex,
                reader=sum(nets)+lex,extra_for_sender=sender)


def public():
    b=(FIELD/"reader.html").read_bytes()
    folder=FIELD/"samples"/"december"
    count=0
    streams=0
    for row in readcsv("market_month.csv"):
        if row["arm"]!="word":
            continue
        data=(folder/(row["symbol"]+".qlm.gz")).read_bytes()
        if hashlib.sha256(gzip.decompress(data)).hexdigest()!=row["sha256"]:
            raise ValueError("released input differs from independent encoding")
        streams+=len(data)
        count+=1
    audit=(folder/"outcomes.csv.gz").stat().st_size
    return dict(streams=streams,markets=count,outcomes=audit,stored=len(b),gzip=len(gzip.compress(b,compresslevel=6,mtime=0)),
                sha256=hashlib.sha256(b).hexdigest())


def budget():
    sizes={r["arm"]:r for r in readcsv("sizes.csv")}
    data=[assets(p,k) for p in ["blind"]+MONTHS for k in (*V1,*SAME)]
    savecsv("packages.csv",data)
    baseline=public()
    rows=[]
    for name in ("word","base","raw","raw_word","candle","shape",*SAME,"barX32","barK32"):
        model={"barX32":"raw","barK32":"candle"}.get(name,name)
        packages=[r for r in data if r["arm"]==model]
        installed=packages[0]["reader"]
        annual=sum(r["reader"] for r in packages[1:])
        frame=int(float(sizes[name]["plain"]))
        avg=float(sizes[name]["gzip_month"])
        cut=math.ceil(installed/frame)
        quantity=16*30
        primary=float(sizes["word"]["gzip_month"])
        saving=avg-primary
        row=dict(arm=name,day=frame,monthly_gzip_per_day=avg,one_model=installed,
                 days_to_equal_one_model=cut,annual_updates=annual,
                 first_day=installed+frame,first_month_16markets=installed+round(quantity*avg),
                 history_extra_days=2 if name.startswith("bar") else 12,
                 history16_bytes=frame*16*(365+(2 if name.startswith("bar") else 12))+annual,
                 first_browser_equivalent=math.ceil(baseline["stored"]/saving) if saving>0 else None,
                 delta_gb_vs_W=365*1000*saving/1e9)
        print(name,row)
        rows.append(row)
    savecsv("costs.csv",rows)
    savefile("browser.json",baseline)
    print(baseline)


if __name__=="__main__":
    budget()

