"""Two same-width legacy messages, each answering just one of the old 66 questions."""
from __future__ import annotations

import os
from pathlib import Path
import sys
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.fields import series
from engine.market import SOURCE,BASE
from language.lexicon import Lexicon
from cohort import panel
from meaning.revision.learn import source,old_prob,design,ORIGIN
from meaning.latequery.build import future
from meaning.latequery.questions import original,events,HERE,GROUPS


def prior(raw,j,lex):
    hist,_ = design(*raw,j)
    _,p = old_prob(hist,lex)
    selected=p[:,[48,55]]
    # First transmit a rounded decimal at the original precision; the second
    # rounding maps onto an agreed, prior 32-point uniform grid.
    high=np.rint(selected*10000).astype("d")
    return np.rint(high*31/10000).astype("u1")


def build(group):
    names,t,ix,_=original(group)
    periods=t.astype("datetime64[s]").astype("datetime64[M]")
    months=np.unique(periods).astype("U")
    packets=np.empty((len(t),2),"u1")
    counts=[]
    targets=[]
    for m in months:
        lex=Lexicon() if group=="blind" else panel.lexicon(ORIGIN[group],m)
        assert lex.d["fields"][[48,55]].tolist()==["amplitude12>1.3","count12>1.75"]
        lo,hi=panel.date(m,-2),panel.date(m)
        count=np.zeros((2,32),"i4")
        yes=np.zeros((2,32,6),"i4")
        for name in (SOURCE if group=="blind" else BASE):
            data=series(name) if group=="blind" else source(group,m,name)
            j=np.flatnonzero((data[1]>=lo)&(data[1]+3900<=hi))
            codes=prior(data,j,lex)
            y=events(future(*data,j))
            for k,idx in enumerate(codes.T):
                count[k]+=np.bincount(idx,minlength=32).astype("i4")
                for i,col in enumerate(y.T):
                    yes[k,:,i]+=np.bincount(idx,col,minlength=32).astype("i4")
        counts.append(count)
        targets.append(yes)
        mask=periods==np.datetime64(m)
        for k,name in enumerate(names):
            rows=np.flatnonzero(mask & (ix==k))
            if not len(rows):
                continue
            if group=="blind":
                raw=series(name,"blind")
                j=np.searchsorted(raw[1],t[rows])
            else:
                raw,j,ts=panel.retrieve("revision-"+group,name,m)
            np.testing.assert_array_equal(raw[1][j],t[rows])
            packets[rows]=prior(raw,j,lex)
        print(group,m,int(count[0].sum()),flush=True)
    if group=="blind":
        with np.load(HERE.parent/"cost/teacher.npz") as f:
            expected=f["probabilities"].reshape(-1,22)[:,[4,11]].astype("d")
            np.testing.assert_array_equal(packets,np.rint(expected*31/10000))
    np.savez_compressed(HERE/("direct_"+group+".npz"),periods=months,n=counts,yes=targets,codes=packets)


if __name__=="__main__":
    for g in GROUPS:
        build(g)
