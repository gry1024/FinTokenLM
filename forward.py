"""Finite prospective experiment and command-line viewer. Times in UTC."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent
for _d in ("src", "data", "experiments"):
    _p = str(_ROOT / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from argparse import ArgumentParser
from pathlib import Path
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="2"
import numpy as np

from engine.market import CACHE,ROOT,iso,utc
from engine.feed import Tape,PRELOAD,now
from engine.prospect import Book,table,receipts
from engine.codec import AT,twcrps

def status(folder):
    calls=receipts(folder)
    rows=list(table(folder))
    print(f"{len(calls)} issuances, {len(rows)} mature")
    if not rows:return
    def score(rows):
        y=np.concatenate([v for r,v in rows])
        print(f"Markets × times = {len(y)}, crossings = {int((y>1).sum())}")
        print("model            Brier      tail     T2")
        for key in ("word","trade","candle","har","simple","error_direct","error_global",
                "error_words","error_control","error_mix","error_soft"):
            if key not in rows[0][0]:continue
            z=np.concatenate([r[key] for r,v in rows])
            p=z[:,AT] if z.ndim>1 else z
            loss=np.mean((p.astype('d')-(y>1))**2)
            tail=f"{twcrps(z,y).mean():.6f}" if z.ndim>1 else "     —  "
            rank=p if key!="simple" else np.concatenate([r["ratio"] for r,v in rows])
            j=np.argsort(-rank.reshape(len(rows),-1),axis=1,kind='stable')[:,:2]
            hits=(np.take_along_axis(y.reshape(len(rows),-1),j,axis=1)>1).sum()
            print(f"{key:<15}  {loss:.6f}  {tail}   {hits}")
    print("Every 5 minutes, overlapping windows")
    score(rows)
    anchors=[r for r in rows if int(r[0]['origin'])%3600==0]
    if anchors:
        print("Calendar hours, disjoint windows")
        score(anchors)

def main():
    p=ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("prime",help="warm 25 hours of inputs for the next cutoff")
    view=sub.add_parser("status",help="show scores from closed outcomes only")
    view.add_argument("folder",type=Path,nargs='?',default=ROOT/"data/live")
    run=sub.add_parser("run",help="start or resume a bounded prospective study")
    run.add_argument("--start",help="UTC e.g. 2026-12-31T09:00")
    run.add_argument("--last",help="last UTC cutoff, e.g. 2027-01-01T06:00")
    run.add_argument("--ticks",type=int,default=1,help="number of forecasts if --last is omitted")
    run.add_argument("--folder",type=Path)
    run.add_argument("--core-only",action="store_true",help="omit auxiliary experiment")
    a=p.parse_args()
    if a.action=="status":return status(a.folder)
    if a.action=="prime":
        cutoff=(now()//1000-5)//300*300
        tape=Tape(PRELOAD).update(cutoff)
        tape.save()
        print("warmed through",iso(tape.stop),"UTC")
        return
    start=utc(a.start) if a.start else (now()//300000+1)*300
    end=utc(a.last) if a.last else start+300*(a.ticks-1)
    if end<start or start%300 or end%300:p.error("use whole five-minute cutoffs, last >= start")
    folder=a.folder or CACHE/"forward"/str(start)
    run=Book(folder,start,end,not a.core_only)
    if run.ingested is None:
        stamp=now()//1000
        if start<=stamp-300:p.error("initial cutoff has passed, use a new time")
        current=(stamp-4)//300*300
        if (run.tape.stop is None or run.tape.stop<current) and current<start:
            run.tape.update(current).save()
    print("Local run:",folder,flush=True)
    run.stream()
    status(folder)

if __name__=="__main__":main()

