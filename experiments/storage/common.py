"""Read only the frozen studies. No downloader, no model fitting."""
from pathlib import Path
import sys,os,json,hashlib,csv,resource

os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",ARROW_NUM_THREADS="1")
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
FIELD=next(p for p in (Path(os.getenv("QL_FIELD",HERE)),*HERE.parents,
                       *(r/"field" for r in HERE.parents))
           if (p/"language"/"model.py").is_file() and (p/"engine"/"market.py").is_file())
sys.path.insert(0,str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
from engine.market import CACHE,NEW,GATE,utc
import numpy as np

LEX=FIELD/"language"/"weights"/"lexicon.npz"
START=utc("2026-12-01")
DAYS=30
DAY=86400
MONTHS=[str(x) for x in np.arange("2025-08","2026-08",dtype="datetime64[M]")]
SAME=("vol","risk","ratio")
SEEDS=(47,131,509)
V1=("word","base","shape","raw","raw_word","candle")
TABLE={"R":"past","RW":"past+word","RV":"past+vol"}
CLOCK=START+300*np.arange(1,DAYS*288+1)
OUT=HERE/"records"

def digest(p):
    return hashlib.sha256(p.read_bytes()).digest()[:8]

def savefile(name,d):
    OUT.mkdir(exist_ok=True)
    (OUT/name).write_text(json.dumps(d,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")

def savecsv(name,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)

def readcsv(name):
    with (OUT/name).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def peak():
    return f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MiB"
