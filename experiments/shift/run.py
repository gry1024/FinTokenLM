"""CPU-only, no downloads. Choose a single panel explicitly."""
from pathlib import Path
import argparse,csv,gzip,json,os,sys
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
FIELD=next(p for p in (Path(os.environ.get("QL_FIELD",HERE)),*HERE.parents,
    *(r/"field" for r in HERE.parents)) if (p/"cohort"/"panel.py").is_file())
sys.path[:0]=[str(HERE.parent),str(FIELD)]
from shift import source
from shift.logic import settle,PRIMARY
from shift.tally import coverage,all_tables,daily,interval,MODES
from cohort.panel import periods
import numpy as np


def save(path,rows,fields=None):
    method=gzip.open if path.suffix==".gz" else open
    with method(path,"wt",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compute(kind,dest,check_prefix=False):
    shifts=[];alerts=[];unknown=[];assignments={}
    models=[*source.NETS,*source.TABLES]
    for j,month in enumerate(periods(kind)):
        for team,d in source.teams(kind,month,check_prefix=check_prefix and j==0):
            assignments[team]=d.assets.tolist()
            shifts.extend(coverage(team,month,d))
            for i,k in zip(*np.nonzero(d.visible&~np.isfinite(d.y))):
                unknown.append(dict(team=team,t=int(d.t[i]),market=str(d.assets[k]),
                    calm=int(d.calm[i,k]),prev=float(d.prev[i,k]),
                    **{m:float(v[i,k]) for m,v in d.p.items()}))
            for mode in MODES:
                for name in [*models,*(["prev"] if mode=="fixed" else [])]:
                    for x in settle(d,name,mode):
                        alerts.append(dict(team=team,**x))
        print(kind,month,flush=True)
    metrics,pairs=all_tables(shifts,alerts,models)
    days=daily(shifts,alerts)
    picked=lambda row:row["team"]=="pooled" and row["scope"]=="all" and row["mode"]=="desk"
    report=dict(sample=kind,teams=assignments,models=models,
        estimates=[m for m in metrics if picked(m)],matched=next(x for x in pairs if picked(x)
        and (x["candidate"],x["reference"])==PRIMARY),interval=interval(days))
    dest.mkdir(parents=True,exist_ok=True)
    save(dest/"teams.csv",shifts)
    save(dest/"pending.csv",unknown,["team","t","market","calm","prev",*models])
    save(dest/"alerts.csv.gz",alerts,["team","t","market","model","mode","full","score","prev",
         "before","contenders","outcome","y","lead"])
    for file,rows in (("value",metrics),("pairs",pairs),("daily",days)):
        save(dest/(file+".csv"),rows)
    (dest/"summary.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    print(report["matched"],report["interval"],flush=True)


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("panel",choices=("client","cohort","early"))
    cmd.add_argument("--out",type=Path)
    cmd.add_argument("--check-prefix",action="store_true",help="rebuild one client prefix")
    arg=cmd.parse_args()
    compute(arg.panel,arg.out or HERE/"records"/arg.panel,arg.check_prefix)
