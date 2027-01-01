"""Reproduce the single-panel summer deployment using the earlier stacked forecaster."""
import os,sys,csv,gzip,argparse
from pathlib import Path

sys.dont_write_bytecode = True
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
if hasattr(os,"nice") and os.nice(0)<8:
    os.nice(8-os.nice(0))
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[3]) / _sub)) if (Path(HERE.parents[3]) / _sub).is_dir() else None

import numpy as np
from prior.stack.fresh.read import MAIN, EXTRA, NAMES, PROB, combine, inspect
from prior.classic.read import calibrated, compare
from prior.stack.read import stamp
from proof.read import Calendar,holm

CONTROL = (("cheap","X"),("without","X"),("without","cheap"))


def panel():
    with np.load(HERE/"summer.npz") as f:
        z = {k:f[k] for k in ("t","asset","y","previous","id_last","id_shape","id_ratio","id_hand")}
        p = {name:f[k].astype(float) for name,k in zip(NAMES,PROB)}
        return (dict(assets=f["assets"].tolist(),months=f["months"].tolist(),
                     hours=len(np.unique(z["t"])),n=len(z["t"])), z, p)


def results(meta,z,p):
    out,weights,history = combine("summer",z,p)
    out["X"] = p["X"]
    weights["X"] = {"X":1.}
    return out,weights,history


def score(meta,z,out,weights):
    y = z["y"]>1
    cal = Calendar(meta,z,168)
    models,pairs = [],[]
    for name,q in out.items():
        flag = q>=.2
        models.append(dict(model=name,n=len(y),events=int(y.sum()),mean_p=q.mean(),
             brier=((q-y)**2).mean(),checks=int(flag.sum()),hits=int((flag&y).sum()),
             false=int((flag&~y).sum()),**{k:weights[name].get(k,0.) for k in NAMES}))
    for a,b in (*MAIN,*EXTRA,*CONTROL):
        v = compare(cal,y,out[a],out[b])
        w = cal.paired((out[a]-y)**2,(out[b]-y)**2)
        pairs.append(dict(candidate=a,reference=b,main=(a,b) in MAIN,**v,holm="",passed="",
                          omit_low=w["loo"][0],omit_high=w["loo"][1],
                          **dict(zip(meta["months"],w["monthly"]))))
    for row,q in zip(pairs,holm([v["p"] for v in pairs[:len(MAIN)]])):
        row.update(holm=q,passed=bool(q<.05 and row["lo"]>0))
    return models,pairs


def save(name,rows):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(HERE/name,"wt",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--at",help="UTC origin, e.g. 2026-08-03T07:00")
    cli.add_argument("--asset")
    cli.add_argument("--emit",action="store_true")
    args = cli.parse_args()
    meta,z,raw = panel()
    p = calibrated(meta,z,raw)
    out,weights,log = results(meta,z,p)
    if args.at:
        inspect(meta,z,p,{k:v for k,v in out.items() if k!="X"},log,args.at,args.asset)
        return
    models,pairs = score(meta,z,out,weights)
    if args.emit:
        save("models.csv",models)
        save("pairs.csv",pairs)
        save("weights.csv.gz",log)
    print("UTC origins",meta["hours"],"market-hours",meta["n"],"events",models[0]["events"])
    for r in pairs:
        q = f"Holm {r['holm']:.4g}" if r["main"] else "secondary"
        print(f"{r['candidate']:13s} vs {r['reference']:13s} {r['reduction']:+.4f}% "
              f"[{r['lo']:+.4f},{r['hi']:+.4f}] {q} checks {r['checks']:+d} net {r['net']:+d}")
    for a,b in MAIN[:2]:
        for tag,x,v in (("added",a,b),("lost",b,a)):
            idx = np.flatnonzero((z["y"]>1)&(out[x]>=.2)&(out[v]<.2))
            if len(idx):
                i = idx[0]
                print(tag,stamp(z["t"][i]),meta["assets"][z["asset"][i]],"W",z["id_last"][i],
                      b,out[b][i],a,out[a][i],"actual/gate",z["y"][i])


if __name__=="__main__":
    run()

