"""Separate chronological fits for the development of the sender. No post-November data."""
from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import json
from threadpoolctl import threadpool_limits
from engine.market import CACHE,BASE,GATE,utc,save
from engine.codec import forecast,AT
from engine.law import survival
from engine.runtime import Engine
from exp.panel import Panel
from exp.pit_source import HERE,DATA,probability
from exp.relay_pilot import local

FOLDS={
    'A':('2026-10-01','2026-11-01','2026-12-01'),
    'B':('2026-09-16','2026-10-01','2026-11-01'),
    'C':('2026-10-01','2026-10-16','2026-11-01'),
    'D':('2026-10-16','2026-11-01','2026-12-01'),
}

def teacher(p,end):
    if end=='2026-10-01':
        return json.loads((HERE/'dev.json').read_text())
    path=HERE/('devu-'+end+'.json')
    if path.is_file():return json.loads(path.read_text())
    from exp.distill import fit
    tr=p.between('2026-09-01',end)
    models=[]
    for k in ('stable','latent'):
        for seed in (90,127,337):
            models.append(fit(p,tr,k,seed=seed,width=32,epochs=4,drop=.25,coef=1.))
    path.write_text(json.dumps(models,separators=(',',':')))
    return models

def obtain(p,tr,cal,end):
    path=HERE/f"screen-{tr}-{end}.npz"
    if path.exists():return
    models=teacher(p,tr)
    keep=p.between(tr,end)
    x=p.X[keep]
    v=np.concatenate([forecast(models,r,p.names) for r in np.array_split(x,6)],axis=1)
    y=p.Y[keep,0]
    q=probability(v,GATE)
    r=probability(v,y)
    keep2=lambda x:x.reshape(-1,p.a)
    vals=local(x,p.names)
    save(path,t=p.time[keep][::p.a],h=vals.reshape(-1,p.a,15),y=keep2(y/GATE),p=keep2(q),r=keep2(r),
         assets=np.asarray(p.symbols))
    print(tr,end,len(y),flush=True)

def dataset(k):
    a,c,b=FOLDS[k]
    path=HERE/f"screen-{a}-{b}.npz"
    with np.load(path) as z:data=dict(z)
    t=data['t']
    tr=t+3900<=utc(c)
    ev=(t>=utc(c))&(t%3600==0)
    return data,tr,ev

if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    with threadpool_limits(2):
        p=Panel(DATA)
        for tr,ca,end in FOLDS.values():
            obtain(p,tr,ca,end)

