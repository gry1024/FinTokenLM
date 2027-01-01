"""Extra diagnostic. Train on hh:00 only, with the hour known to all receivers."""
from __future__ import annotations
import os
from pathlib import Path
import sys

for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import SOURCE,BASE
from engine.fields import series
from engine.codec import assign
from cohort import panel
from language.lexicon import Lexicon
from meaning.revision.learn import ORIGIN,source,design,old_prob
from meaning.latequery.questions import ARMS,GROUPS,HERE,events
from meaning.latequery.build import future


def collect(group,m):
    lex=Lexicon() if group=="blind" else panel.lexicon(ORIGIN[group],m)
    start=panel.date(m,-2)
    end=panel.date(m)
    n=np.zeros((4,24,32), "i4")
    positive=np.zeros((*n.shape,6), "i4")
    for sym in (SOURCE if group=="blind" else BASE):
        b,t,u=series(sym) if group=="blind" else source(group,m,sym)
        j=np.flatnonzero((t>=start)&(t+3900<=end)&(t%3600==0))
        hist,hand=design(b,t,u,j)
        x,p=old_prob(hist,lex)
        w=assign((p-lex.d["center"])*lex.d["factor"],lex.d["book"])
        s=assign(x,lex.d["shape"])
        h=t[j]//3600%24
        scores=events(future(b,t,u,j))
        for k,idx in enumerate(np.column_stack([w,s,hand]).T):
            np.add.at(n[k],(h,idx),1)
            np.add.at(positive[k],(h,idx),scores)
    return n,positive


if __name__=="__main__":
    months,counts,positives=[],[],[]
    for group in GROUPS:
        with np.load(HERE/(group+".npz")) as z:
            for m in z["periods"]:
                n,p=collect(group,m)
                months.append(m)
                counts.append(n)
                positives.append(p)
                print(group,m,n[0].sum(),flush=True)
    np.savez_compressed(HERE/"hourly.npz",periods=months,n=counts,yes=positives)
