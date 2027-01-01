"""Shared units. The study reads completed forecasts and does not fetch data."""
from pathlib import Path
import os,sys,csv,json,time
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
sys.dont_write_bytecode=True
try:
    import resource
except ImportError:
    resource=None
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"data/results"; CACHE_LOCAL=ROOT/"cache"
for path in (OUT,CACHE_LOCAL): path.mkdir(exist_ok=True)
START=time.perf_counter()
PERIODS=[str(np.datetime64("2025-08","M")+i) for i in range(12)]
SPLITS={"history":PERIODS,"blind":["blind"]}
CODES={"R":"past","R+W":"past+word","R+vol":"past+vol","R+ratio":"past+ratio","R+shape":"past+shape"}
LAWS={"trade":"trade","local":"independent","joint":"community",
      "candle":"candle","har":"har","loghar":"ols_loghar","simple":"simple"}
NETWORK={"T-W":"word","T-IPD":"base","T-XW":"raw_word","T-X":"raw","T-K":"candle"}
P_NAMES=(*CODES,*LAWS,*NETWORK)
PAIRS=[("R+W",ref) for ref in ("R","R+vol","trade","local","joint")]+[("T-W","T-IPD"),("T-XW","T-X")]
def note(*s):
    mem=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024) if resource else 0
    print(*s,f"{time.perf_counter()-START:.1f}s {mem}MiB",flush=True)
def write_rows(key,rows):
    file=OUT/(key+".csv")
    with file.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
def stamp(t):
    return str(np.datetime64(int(t),"s"))[:16].replace("T"," ")
def position(m,s):
    return np.clip(np.divide(m,s,out=np.ones_like(m,dtype=float),where=s>0),0.,1.)
def fields(names):
    return np.stack(list(names.values()),axis=0)
def output(part):
    rows=[]
    for p in SPLITS[part]:
        with np.load(CACHE_LOCAL/(p+".npz")) as z:
            rows.append(dict(z))
    d=dict(assets=rows[0]["assets"],months=SPLITS[part])
    d["month"]=np.concatenate([np.full(len(z["t"]),j) for j,z in enumerate(rows)])
    for key in rows[0]:
        if key=="assets":
            assert all(np.array_equal(v[key],d[key]) for v in rows)
        elif key.startswith(("train_","exit_")):
            d[key]=np.stack([v[key] for v in rows])
        else:
            d[key]=np.concatenate([v[key] for v in rows])
    return d
