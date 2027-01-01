"""Same-window, known UTC time of day. No prices or calendar-fit archives needed."""
from __future__ import annotations
import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from meaning.latequery.questions import GROUPS,HERE,ARMS,reader
from meaning.latequery.score import write_csv,row_data
from meaning.read import REG
from proof.read import Calendar


def solve(n,y,clock_only=False):
    # Rows are intercept, 24 hours, and (if available) the 32 code indicators.
    hour=n.sum(1)
    total=n.sum(0)
    gram=np.zeros((57,57))
    gram[0]=np.r_[n.sum(),hour,total]
    gram[:,0]=gram[0]
    gram[1:25,1:25]=np.diag(hour)
    gram[25:,25:]=np.diag(total)
    gram[1:25,25:]=n
    gram[25:,1:25]=n.T
    rhs=np.vstack((y.sum((0,1)),y.sum(1),y.sum(0)))
    gram+=np.diag(np.r_[0.,np.full(56,REG)])
    if clock_only:
        gram=gram[:25,:25]
        rhs=rhs[:25]
    beta=np.linalg.solve(gram,rhs)
    tab=beta[0]+beta[1:25,None,:]
    if not clock_only:
        tab=tab+beta[None,25:,:]
    return np.rint(tab.clip(0,1)*10000)/10000


def evaluate(group,hourly,with_hour):
    assets,t,ix,ids,y,_,_=row_data(group)
    meta=dict(n=len(t),hours=len(np.unique(t)),assets=assets)
    calendar=Calendar(meta, dict(t=t,asset=ix,previous=np.zeros(len(t))),168)
    month=t.astype("datetime64[s]").astype("datetime64[M]")
    hour=t//3600%24
    clocks=hourly["periods"].tolist()
    arms=(*ARMS,"clock")
    fit={k:np.empty_like(y) for k in arms}
    for m in np.unique(month):
        index=clocks.index(str(m))
        on=month==m
        n=hourly["n"][index]
        q=hourly["yes"][index]
        for j,k in enumerate(ARMS):
            if with_hour:
                tab=solve(n[j],q[j])
                fit[k][on]=tab[hour[on],ids[on,j]].reshape(-1,3,2)
            else:
                tab=reader(n[j].sum(0),q[j].sum(0)).astype("d")/10000
                fit[k][on]=tab[ids[on,j]].reshape(-1,3,2)
        if with_hour:
            ref=solve(n[0],q[0],True)
            fit["clock"][on]=ref[hour[on],0].reshape(-1,3,2)
        else:
            fit["clock"][on]=np.rint(10000*q[0].sum((0,1))/n[0].sum()).reshape(3,2)/10000
    errors={k:v-y for k,v in fit.items()}
    terms={
        "all":{k:(e*e).mean((1,2)) for k,e in errors.items()},
        "order":{k:np.mean((e[:,:,0]-e[:,:,1])**2,axis=1)/4 for k,e in errors.items()},
    }
    for component,loss in terms.items():
        for ref in ("C","S","H","clock"):
            r=calendar.paired(loss["W"],loss[ref])
            low,high=r["blocks"]["168"]["percent"]
            label = "hourly_utc" if with_hour else "hourly"
            if not with_hour and ref=="clock":
                ref="mean"
            print(group,label,component,ref,np.round([r["percent"],low,high],4))
            yield dict(group=group,mode=label,component=component,ref=ref,n=r["n"],W=r["model"],
                       other=r["reference"],absolute=r["absolute"],pct=r["percent"],
                       low=low,high=high,wins=r["wins"],markets=r["assets"])


if __name__=="__main__":
    with np.load(HERE/"hourly.npz") as f:
        data=dict(f)
    write_csv("hourly.csv",[row for g in GROUPS for utc in (False,True)
                            for row in evaluate(g,data,utc)])
