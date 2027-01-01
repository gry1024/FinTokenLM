"""Fit independent direct models on two months. Learn words from forecast distributions in a third."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import hashlib
import numpy as np
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import GATE,CACHE,ROOT,BASE,utc,save
from engine.codec import forecast,predicted_cdf,encode,GRID,AT
from exp.distill import fit
from exp.panel import Panel
from exp.study import D,SEEDS
from exp.frontier import robust
from sklearn.isotonic import IsotonicRegression

MODES={"trade":["stable","latent"],"candle":["kcompact","klean"],"har":["har"]}
SETTINGS=dict(epochs=4,width=32,drop=.25,coef=1.)
BOOK=dict(n=256,w=.30,scale=1.)
def export(p,dest,train,cal,modes=MODES,seeds=SEEDS,settings=SETTINGS,book_config=BOOK):
    dest=Path(dest); dest.mkdir(exist_ok=True,parents=True)
    x=IsotonicRegression(out_of_bounds='clip').fit(p.s[train],p.event[train].astype(float))
    np.savez_compressed(dest/'simple.npz',x=x.X_thresholds_,y=x.y_thresholds_)
    for name,channels in modes.items():
        path=dest/(name+'.json')
        models=[]
        for mode in channels:
            for seed in seeds:
                net=fit(p,train,mode,seed=seed,**settings)
                models.append(net)
                print(name,mode,seed,flush=True)
        path.write_text(json.dumps(models,separators=(',',':')))
        if name=='trade':
            cuts=forecast(models,p.X[cal],p.names)
            law=predicted_cdf(cuts)
            book=robust(law,**book_config)
            book['centers']=np.asarray(book['table'],dtype='<f4')
            ids=encode(book,law)
            np.savez_compressed(dest/'dictionary.npz',metric=book['metric'],columns=book['columns'],
                                law=np.asarray(book['table'],dtype='<f4'),count=np.bincount(ids,minlength=len(book['table'])),
                                grid=GRID)
            path=CACHE/'fields'/'cal-models.npz' if dest==ROOT/'src/models' else dest.parent/'calibration.npz'
            save(path,curves=law,ids=ids,time=p.time[cal],asset=p.id[cal],
                 y=p.Y[cal],s=p.s[cal])
    meta=dict(train=[int(p.time[train].min()),int(p.time[train].max()),int(train.sum())],
              vocabulary=[int(p.time[cal].min()),int(p.time[cal].max()),int(cal.sum())],
              levels=GRID.tolist(),gate=GATE,groups=modes,seeds=seeds,settings=settings,book=book_config,
              symbols=list(p.symbols),names=list(p.names))
    (dest/'fit.json').write_text(json.dumps(meta,indent=1))

def build():
    data=Panel(D)
    torch_date='2026-11-01'
    tr=data.between("2026-09-01",torch_date)
    cal=data.between(torch_date,"2026-12-01")
    export(data,ROOT/'src/models',tr,cal)
    with open(ROOT/'data/assets'/'sources.json') as f:notes=json.load(f)
    (ROOT/'src/models'/'units.json').write_text(json.dumps({a["asset"]:a["scale"] for a in notes},indent=1))
if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    with threadpool_limits(2):build()

