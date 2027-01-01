"""Recompute all three effects from the small daily table. Requires NumPy only."""
import csv, gzip, json, sys, os
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
import numpy as np
from metrics import draw_day_counts

def solve(rows):
    dates=sorted(set(r["day"] for r in rows))
    symbols=sorted(set(r["market"] for r in rows))
    index={(r["day"],r["market"]):r for r in rows}
    def data(k):
        return np.array([[float(index[d,s][k]) for s in symbols] for d in dates],float)
    count=data("n")
    n=int(count.sum()); positives=int(data("events").sum())
    out=dict(n=n,events=positives,rate=positives/n,dates=len(dates),markets=len(symbols),
             active_days=int((count.sum(1)>0).sum()),active_markets=int((count.sum(0)>0).sum()))
    for arm in ("a","b"):
        flags=int(data(arm+"_flags").sum())
        tp=int(data(arm+"_tp").sum())
        out[arm]=dict(prediction=data(arm+"_sum").sum()/n,brier=data(arm+"_bs").sum()/n,
                      alerts=flags,tp=tp,fp=flags-tp,fn=positives-tp)
    delta=data("a_bs")-data("b_bs")
    out["difference"]=delta.sum()/n
    out["seed_differences"]={seed:(data("a_"+seed)-data("b_"+seed)).sum()/n
                               for seed in ("47","131","509")}
    for span in (3,7):
        draws=draw_day_counts(len(dates),span,5000)
        z=draws@count.sum(1)
        v=(draws@delta.sum(1))[z>0]/z[z>0]
        out[f"days_{span}"]=dict(
            ci95=np.quantile(v,[.025,.975]).tolist(),
            simultaneous=np.quantile(v,[.025/3,1-.025/3]).tolist())
    for axis,noun,names in ((1,"day",dates),(0,"market",symbols)):
        size=n-count.sum(axis)
        keep=size>0
        changes=(delta.sum()-delta.sum(axis))[keep]/size[keep]
        labels=np.asarray(names)[keep]
        out["leave_one_"+noun]=dict(min=float(changes.min()),max=float(changes.max()),
            lowest_when_omitted=str(labels[changes.argmin()]),highest_when_omitted=str(labels[changes.argmax()]))
    return out

def main():
    folder=Path(__file__).resolve().parent
    if "--transfer" in sys.argv:
        folder=folder/"transfer"
    folder=folder/"results"
    with gzip.open(folder/"daily.csv.gz","rt",encoding="utf8") as f:
        data=list(csv.DictReader(f))
    result={c:solve([r for r in data if r["case"]==c]) for c in ("before","after","refresh")}
    for k,x in result.items():
        print(k,x["n"],x["events"],"Brier",*(f"{x[a]['brier']:.8f}" for a in ("a","b")),
              "control minus new",format(x["difference"],".8g"),"simultaneous",x["days_3"]["simultaneous"])
    body=json.dumps(result,allow_nan=False,ensure_ascii=False,indent=2)+"\n"
    path=folder/"primary.json"
    if "--write" in sys.argv:
        path.write_text(body,encoding="utf8")
    elif path.is_file():
        expected=json.loads(path.read_text(encoding="utf8"))
        for k in result:
            if abs(expected[k]["difference"]-result[k]["difference"])>1.e-9:
                raise ValueError("contrast differs from saved report")
        print("Saved Brier contrasts reproduced.")
if __name__=="__main__":
    main()
