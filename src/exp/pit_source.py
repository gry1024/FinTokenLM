"""One strictly prior teacher. Its rank errors are targets for a second stage."""
import sys
from pathlib import Path
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import GATE,ROOT,CACHE,BASE,utc,save
from engine.law import survival
from engine.codec import GRID,AT,forecast,predicted_cdf
from exp.panel import Panel

DATA=CACHE/'fields'/'dense.npz'
HERE=CACHE/'rank'
HERE.mkdir(exist_ok=True,parents=True)
def probability(z,y):
    return survival(z,np.log(np.maximum(y,1.e-8))).mean(0)

def records(p,tr,read,nets,path):
    if not nets:
        from exp.distill import fit
        for group in ('stable','latent'):
            for seed in (90,127,337):
                net=fit(p,tr,group,seed=seed,width=32,epochs=4,drop=.25,coef=1.)
                print('teacher',group,seed,flush=True)
                nets.append(net)
    k=np.where(read)[0]
    z=np.concatenate([forecast(nets,p.X[j],p.names) for j in np.array_split(k,7)],axis=1)
    y=p.Y[k,0]
    v=probability(z,y)
    # A small interpolation grid for estimating conditional CDFs
    save(path,z=z.astype('f'),exceed=v.astype('f'),idx=k)
    if tr is not None:path.with_suffix(".json").write_text(json.dumps(nets))

def init():
    import torch
    torch.set_num_threads(2)
    p=Panel(DATA)
    tr=p.between("2026-09-01","2026-10-01")
    read=p.between("2026-10-01","2026-12-01")
    if not (HERE/'dev.npz').exists():records(p,tr,read,[],HERE/'dev.npz')
    nets=json.loads((ROOT/'src/models/trade.json').read_text())
    cal=p.between("2026-11-01","2026-12-01")
    if not (HERE/'cal.npz').exists():records(p,None,cal,nets,HERE/'cal.npz')

if __name__=='__main__':init()

