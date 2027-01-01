"""Replay the July readers on later recipients without changing any source files."""
from pathlib import Path
import argparse, hashlib, json, os, resource, sys, time

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
if hasattr(os,"nice") and os.nice(0)<8:
    os.nice(8-os.nice(0))
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0,str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
import numpy as np
from prior.stack.fresh import inference, fit
from prior.stack.fresh.issue import one
from cohort import panel
from engine.market import CACHE, GATE, save

os.environ["OMP_NUM_THREADS"] = "1"
WORK = CACHE / "summer-stack-july"
fit.WORK = WORK  # This process owns only the summer cache.
MONTH = "2026-07"
SOURCE = "cohort"
PERIODS = ("2026-08","2026-09","2026-10","2026-11")
DATA = "keep-july"
RECORDS = ROOT / "experiments/meaning/transfer"


def recipients():
    roster = json.loads((RECORDS/"names.json").read_text())
    coverage = json.loads((RECORDS/"coverage.json").read_text())
    names = roster["assets"]
    assert roster["epoch"]=="2026-04" and set(names)==set(coverage)
    hours = {}
    for s in names:
        for r in coverage[s]:
            m = r["month"]
            if m in PERIODS:
                assert r["market"]==s and r["start"]==panel.date(m)
                hours[s,m] = max(0,1+(r["finish"]-r["start"]-3900)//3600)
    return names,hours


def source_manifest():
    """Fit cheap readers on source markets only. Keep their original specification."""
    fit.train(SOURCE,MONTH)
    archive = WORK/(MONTH+"-linear.npz")
    with np.load(archive) as f:
        digest = hashlib.sha256()
        for k in sorted(f.files):
            digest.update(k.encode()+f[k].tobytes())
        trained = int(f["n"])
    base = CACHE/"walk"/MONTH/"sequence"
    files = [base/"lexicon.npz",CACHE/"combination"/MONTH/"ratio.npz"]
    for seed in inference.SEEDS:
        files.extend((base/f"raw-{seed}.pt",base/f"base-{seed}.pt",
                      CACHE/"same_price"/MONTH/f"ratio-{seed}.pt"))
    return dict(train=trained,linear_arrays=digest.hexdigest(),seeds=list(inference.SEEDS),
                checkpoint={str(p.relative_to(CACHE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def forecast():
    lock = (HERE/"source.json").read_bytes()
    assert json.loads(lock)==source_manifest()
    tag = hashlib.sha256(lock+(HERE/"冻结.sha256").read_bytes()).hexdigest()
    names,hours = recipients()
    lex = panel.lexicon(SOURCE,MONTH)
    specs = panel.specs(SOURCE,MONTH)
    models = dict(inference.readers(SOURCE,MONTH,lex,specs))
    readers = fit.coefficients(MONTH)
    units = np.array([panel.scale(panel.monthfile(DATA,s,"2026-04")[0]) for s in names])
    start = time.monotonic()
    chunks = []
    for m in PERIODS:
        for j,s in enumerate(names):
            n = hours.get((s,m),0)
            if not n:
                continue
            path = WORK/tag/f"{m}-{s}.npz"
            if not path.exists():
                (b,stamps,_),ix,t = panel.retrieve(DATA,s,m)
                assert len(ix)==n
                # The default month-specific unit is deliberately discarded.
                record = one(((b,stamps,units[j]),ix,t),models,lex,specs,readers)
                save(path,asset=np.full(n,j,dtype="u1"),**record)
            with np.load(path) as f:
                assert len(f["t"])==n
                chunks.append(dict(f))
            print(m,s,len(chunks),round(time.monotonic()-start,1),"s",
                  int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),"MiB",flush=True)
    rows = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    order = np.lexsort((rows["asset"],rows["t"]))
    save(HERE/"summer.npz",assets=names,months=PERIODS,gate_bp=GATE*units[:,0],
         source=tag,**{k:v[order] for k,v in rows.items()})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare",action="store_true",help="recreate the manifest of source fits")
    arg = cli.parse_args()
    if arg.prepare:
        (HERE/"source.json").write_text(json.dumps(source_manifest(),indent=1)+"\n")
    else:
        forecast()

