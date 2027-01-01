"""What if the historical message were a single five-bit forecast instead?"""
from __future__ import annotations

import os
import sys
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from meaning.latequery.questions import HERE,GROUPS,reader
from meaning.latequery.score import row_data,write_csv
from proof.read import Calendar


def evaluate(group):
    assets,t,ix,_,y,p,_=row_data(group)
    with np.load(HERE/("direct_"+group+".npz")) as f:
        periods=f["periods"]
        codes=f["codes"]
        n=f["n"]
        yes=f["yes"]
    month=t.astype("datetime64[s]").astype("datetime64[M]")
    names=("amplitude12>1.3","count12>1.75")
    calendar=Calendar(dict(assets=assets,hours=len(np.unique(t))),
                      dict(t=t,asset=ix,previous=np.zeros(len(t))),168)
    with np.load(HERE/(group+".npz")) as orig:
        assert np.all(n.sum(2)==orig["n"][:,0:1].sum(2))
        assert np.all(yes.sum(2)==orig["yes"][:,0:1].sum(2))
    for k,ref in enumerate(names):
        pred=np.empty_like(y)
        for i,m in enumerate(periods):
            tab=reader(n[i,k],yes[i,k]).astype("d")/10000
            mask=month==np.datetime64(m)
            pred[mask]=tab[codes[mask,k]].reshape(-1,3,2)
        errors=p["W"]-y,pred-y
        for name,loss in (
            ("all",[(a*a).mean((1,2)) for a in errors]),
            ("order",[((a[:,:,0]-a[:,:,1])**2).mean(1)/4 for a in errors]),
        ):
            r=calendar.paired(*loss)
            lo,hi=r["blocks"]["168"]["percent"]
            print(group,name,ref,np.round([r["percent"],lo,hi],4))
            yield dict(group=group,component=name,ref=ref,n=r["n"],W=r["model"],
                       other=r["reference"],absolute=r["absolute"],pct=r["percent"],
                       low=lo,high=hi,wins=r["wins"],markets=r["assets"])


if __name__=="__main__":
    write_csv("direct.csv",[r for group in GROUPS for r in evaluate(group)])
