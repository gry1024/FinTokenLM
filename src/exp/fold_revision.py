"""Deterministic pre-scoring step for the update vocabulary and its controls."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import json
import gc
from threadpoolctl import threadpool_limits
from engine.market import ROOT,GATE,CACHE,save,utc
from engine.runtime import Engine
from engine.codec import predicted_cdf,forecast,encode
from engine.revision import features
from exp.pit_source import probability
from exp.window import PERIODS,PATH,date
from exp.panel import Panel
from exp.train_revision import train

CONTROLS=("sham","shape","plain","event")
def setup(period):
    if period=='blind':
        return Panel(CACHE/'fields'/'dense.npz'),Engine(),utc("2026-11-01"),utc("2026-12-01")
    return Panel(PATH/period/"train.npz"),Engine(PATH/period/'models'),date(period,-1),date(period)

def prepare(period):
    p,engine,start,end=setup(period)
    ix=(p.time>=start)&(p.time+3900<=end)
    x=p.X[ix]
    t=p.time[ix]
    y=p.Y[ix,0]
    z=np.concatenate([forecast(engine.models['trade'],a,engine.names) for a in np.array_split(x,5)],axis=1)
    h,names=features(x,engine.names,z)
    v=probability(z,y)
    mid=start+15*86400
    law=predicted_cdf(z)
    dest=PATH/period
    save(dest/'calibration.npz',curves=law,ids=encode(engine.book,law),time=t,asset=p.id[ix],y=p.Y[ix],s=p.s[ix])
    learn=t+3900<=mid
    read=t>=mid
    if period=='blind':save(CACHE/'fields/cal-models.npz',curves=law,ids=encode(engine.book,law),
                    time=t,asset=p.id[ix],y=p.Y[ix],s=p.s[ix])
    for m in ['delta:2',*CONTROLS]:
        path=dest/('r8.json' if m=='delta:2' else m+'.json')
        if path.exists():continue
        cfg=train(h,names,y/GATE,v,learn,read,m,8)
        cfg['meta'].update(period=[int(start),int(mid),int(end)],teacher=engine.parameters)
        s=json.dumps(cfg,separators=(',',':'))
        path.write_text(s)
        if period=='blind' and m=='delta:2':
            if (ROOT/'src/revisions/r8.json').read_text()!=s:raise ValueError("frozen word model diverged")
        print('trained',period,m,flush=True)

if __name__=="__main__":
    with threadpool_limits(2):
        for f in sys.argv[1:] or ['blind',*PERIODS]:
            prepare(f)
            gc.collect()

