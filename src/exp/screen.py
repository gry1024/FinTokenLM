"""Explore stabilizers on 63 markets through November. Never select on the December panel."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from exp.distill import *
from engine.law import forward,transform
from engine.market import utc
from collections import defaultdict

MODES='kcompact klean har lean physical sparse latent minimal movement count stable2 wide2 trade slope path stable'.split()
def run(modes,epochs=7,width=32,drop=.25,coef=1.,rep=3):
    p=Panel()
    _,_,d=p.fold()
    tr=p.between('2026-09-01','2026-11-05')
    for mode in modes:
        by=defaultdict(list)
        def collect(k,net):
            z=infer(net,p.X[d],p.names)
            by[k].append(z)
        for seed in [90,127,337,87,533][:rep]:
            spec=fit(p,tr,mode,coef,seed,epochs,drop,width,watch=collect)
        for k,arr in by.items():
            v=np.mean([survival(z,np.log(GATE)) for z in arr],axis=0)
            name=f"{mode}-{k+1}"
            brief(name,score(v,p.event[d],p.a,p.core[d]))
        out=CACHE/"fields"/"cross"
        out.mkdir(exist_ok=True)
        save(out/f"{mode}-{coef}-{epochs}-{width}.npz",z=np.asarray(arr),y=p.Y[d],t=p.time[d],a=p.id[d])

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):run(sys.argv[1:] or MODES)

