"""python -B run.py client    # or cohort / early after release"""
from dispatch import ROOT,ARMS,PIECES,LEVELS,SIZE,names,np
from exchange import tape,fill
from data import load,SAMPLES
from report import summarize,dump
from datetime import datetime,timezone
from pathlib import Path
import argparse,resource


def details(kind,r,i,tag):
    nameset=np.asarray(names(kind))
    ts=int(r["t"][i])
    txt=datetime.fromtimestamp(ts,timezone.utc).strftime("%Y-%m-%d %H:%M")
    asset=nameset[r["symbol"][i]]
    q=tape(kind,asset,txt[:7],[ts])
    common=(r["t"]==ts)&(r["team"]==r["team"][i])
    times=[]
    flows=[fill(q,.01,n)[0] for n in range(3)]
    for j in range(12):
        price=q.close[0,j]
        times.append(dict(end=10+j*5,close=price[-1]*q.price[0],sell_quote=q.selling[0,j].sum(),
                units=[SIZE*x[j].sum() for x in flows],
                cash=[SIZE*(x[j]*price).sum()*.9995 for x in flows]))
    methods={}
    for n,key in enumerate(ARMS):
        label=int(r["action"][i,n])
        cash=r["main_cash"][i,label]*.9995
        rem=(1.-r["main_size"][i,label])*r["end"][i]
        methods[key]=dict(score=r["scores"][i,n] if key not in ("TWAP","all_fast") else None,
                      rank=r["rank"][i,n] if key not in ("TWAP","all_fast") else None,
                      speed=LEVELS[label],net=cash*SIZE,residual=rem*SIZE,loss=(1.-cash-rem)*1.e4)
    return dict(tag=tag,asset=str(asset),t=ts,utc=txt,n=int(common.sum()),
            arrival=q.price[0],release=q.price[0]*q.buffer[0],terminal=q.price[0]*q.end[0],
            gate_bp=r["gate"][i],rv_bp=r["rv"][i],methods=methods,steps=times)


def run(kind,dest):
    folder=dest/kind
    folder.mkdir(parents=True,exist_ok=True)
    r=load(kind)
    doc=summarize(r,folder)
    loss,ref=doc.pop("loss"),doc.pop("ref")
    pick=lambda x:int(np.argmax(np.where(r["complete"],x,-np.inf)))
    doc.update(sample=kind,unit=SIZE,fee_bp=5,participation=.01,
        plans={k:(SIZE*p).tolist() for k,p in zip(LEVELS,PIECES)},
        cases=[details(kind,r,pick(x),tag) for tag,x in
               (("best",ref-loss),("costliest",loss-ref),("worst",loss))])
    dump(folder,doc)
    print(kind,doc["orders"],"pending",doc["pending"],doc["random"])
    for row in doc["models"]:
        print(row["arm"],*(round(row[k],5) for k in ("adverse","signed","es99","worst","basket","filled","minutes")))
    for row in doc["comparisons"]:
        if row["ref"] in ("IPD","TWAP"):
            print(row)
    print("peak",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,"MiB")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("kind",choices=SAMPLES)
    cli.add_argument("--out",type=Path,default=ROOT/"records")
    args=cli.parse_args()
    run(args.kind,args.out)
