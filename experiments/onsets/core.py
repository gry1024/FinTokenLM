"""Shared units for the small onsets study. No data are downloaded or built."""
import os
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
from pathlib import Path
import sys, csv, time
try:
    import resource
except ImportError:
    resource=None
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
FIELD=next((p for p in (Path(os.getenv("ONSETS_FIELD",ROOT)),*ROOT.parents,*(r/"field" for r in ROOT.parents))
            if (p/"language"/"lexicon.py").is_file()),None)
if FIELD is None:
    raise RuntimeError("Set ONSETS_FIELD to the directory containing language/ and engine/")
sys.path.insert(0,str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
from language.lexicon import Lexicon
from language.tape import PATH, clock, anchor, GATE, MAG
from engine.market import SOURCE, NEW, utc, iso
TRANSFER="--transfer" in sys.argv
RECORD=ROOT/"experiments/transfer" if TRANSFER else ROOT
if TRANSFER:
    SOURCE=NEW
SPLIT="blind" if TRANSFER else "dev"
TRAIN="fit" if TRANSFER else "oct"
OUT=RECORD/"results"; OUT.mkdir(exist_ok=True)
SCRATCH=RECORD/"cache"; SCRATCH.mkdir(exist_ok=True)
ARMS=("base","word")
SEEDS=(47,131,509)
START=utc("2026-12-02T01:00") if TRANSFER else utc("2026-11-01")
END=utc("2026-12-30T22:00")+3900 if TRANSFER else utc("2026-12-01")
T=np.arange(START,END-3900+1,3600,dtype=np.int64)
N=len(T)
NQ=(END-START-3900)//300+1
DAY0=START//86400
DAYS=(END-3900)//86400-DAY0+1
STARTED=time.perf_counter()
def note(*args):
    print(*args, round(time.perf_counter()-STARTED,1),"s",
          round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024) if resource else "n/a","MiB",flush=True)
def write_csv(name,rows):
    with (OUT/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
def dev(sym,lex=None):
    # One day of history before the selected origins, ending after the last settlement.
    with np.load(PATH/SPLIT/(sym+".npz")) as f:
        t=f["t"];k=np.searchsorted(t,START)
        sl=slice(k-287,np.searchsorted(t,END,side="right"))
        t=t[sl]; a=f["a"][sl]; codes=f["c"][sl]; u=float(f["u"][0])
        if lex is not None:
            x=f["x"][sl]; candles=f["k"][sl]
            w=lex.encode(x,candles)[3]
            codes=np.column_stack((codes,w))
    assert t[287]==START and t[-1]==END and (np.diff(t)==300).all()
    return t,a,codes,u
