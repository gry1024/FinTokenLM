"""Supplement to a *bounded* prospective run. Reads only sealed inputs and forecasts."""
from __future__ import annotations
from pathlib import Path
import sys
import os
import time
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import ROOT,iso,save
from engine.prospect import read,digest,announce
from engine.feed import now,arrays,Tape
from engine.runtime import Engine
from engine.revision import Revision

def run(folder):
    folder=Path(folder)
    engine=Engine()
    revision=Revision()
    src=folder/'spec.json'
    base=read(src)
    out=folder/'r8'
    out.mkdir(exist_ok=True)
    files=['docs/校正词前瞻.md','src/exp/revision_live.py','src/revisions/r8.json','src/engine/revision.py']
    cfg=dict(main=digest(src),files={k:digest(ROOT/k) for k in files})
    if (out/'spec.json').exists():
        if cfg!=read(out/'spec.json'):raise ValueError('supplement mismatch')
    else:announce(out/'spec.json',cfg)
    prev=digest(out/'spec.json')
    print("base",cfg['main'],"supplement",prev,flush=True)
    tape=Tape()
    end=base["last"]+300
    while True:
        try:
            for path in sorted((folder/'data').glob("*.npz")):
                t=int(path.stem)
                if tape.stop is not None and t<=tape.stop:continue
                if t>base["last"]:return
                call=folder/'calls'/f'{t}.json'
                meta=out/f"{t}.json"
                if not call.exists() and time.time()<t+300:break
                snap=arrays(path)
                tape.append(snap['g'],snap['m'])
                if meta.exists():
                    prev=digest(meta)
                    continue
                if not call.exists() or time.time()>=t+300:continue
                seal=read(call)
                if not seal['valid']:continue
                pred=arrays(folder/'pred'/f'{t}.npz')
                forecast=revision.snapshot(engine,tape.view(),pred['trade'])
                new=out/f"{t}.npz"
                save(new,**forecast)
                with new.open('rb+') as f:os.fsync(f.fileno())
                data=dict(origin=t,parent=digest(call),pred=digest(new),previous=prev)
                clock=now()
                data.update(issued_ms=clock,valid=seal['issued_ms']<=clock<(t+300)*1000)
                announce(meta,data)
                prev=digest(meta)
                print(iso(t),'valid',data['valid'],'latency',round(clock/1000-t,2),flush=True)
            if time.time()>=end or tape.stop==base["last"]:return
            ready=(tape.stop+300 if tape.stop else base["first"])+4
            time.sleep(max(1.,min(180.,ready-time.time())))
        except Exception as exc:
            print(type(exc).__name__,str(exc)[:200],flush=True)
            time.sleep(4)
            tape=Tape()
            prev=digest(out/'spec.json')

if __name__=='__main__':
    run(sys.argv[1] if len(sys.argv)>1 else ROOT/'data/live')

