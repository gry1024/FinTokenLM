"""Recreate terminal issues before a gap using only the prefix through the issue."""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys, os
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
HERE=Path(__file__).resolve().parent
FIELD=Path(os.environ.get("QL_FIELD", HERE.parent))
sys.path.insert(0,str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
import numpy as np
import torch
from engine.market import GATE
from engine.codec import predicted_cdf, AT
from cohort import panel
from cohort.forecast import load, SEEDS, ARMS, KINDS
from language.tape import prepare
from language.stream import features, LENGTH, WARM
from language.model import mix
from context.levels import infer
from exp.window import date
from proof.read import load as proof

torch.set_num_threads(1)


@torch.inference_mode()
def score(group, month, b, t, unit):
    """Past rows only. The hour head never needs labels at the next step."""
    n=LENGTH+WARM
    b,t=b[-n:],t[-n:]
    assert len(t)==n and (np.diff(t)==300).all()
    x,k,a,c=prepare(b,t,unit)
    lex=panel.lexicon(group,month)
    spec=panel.specs(group,month)
    d=features(dict(x=x,k=k,a=a,c=c,t=t),lex)
    for code in KINDS:
        d[code]=infer(spec[code],x)[0]
    inputs={key:torch.as_tensor(value[None,-LENGTH:],dtype=torch.long if value.dtype.kind in "iu" else None)
            for key,value in d.items()}
    source=SimpleNamespace(home=panel.home(group),month=month,lex=lex,specs=spec,data=inputs,ix=torch.tensor([LENGTH-1]))
    out={"previous":float(np.float32(np.linalg.norm(b[-12:,11])/(unit[0]*GATE)))}
    for arm in (*ARMS,*KINDS):
        theta=[]
        for seed in SEEDS:
            model,data=load(source,arm,seed)
            h,_=model.encoder(data)
            theta.append(mix(model.hour(h[:,-1]),data["ac"][:,-1,model.scale],True).numpy())
        out["p__"+arm]=float(predicted_cdf(np.stack(theta))[0,AT])
    return out


def boundary(group,symbol,m):
    """Use the observable part including the last hour, even for a zero-label month."""
    def path(offset):
        which=str(np.datetime64(m,"M")+offset)
        if group=="client":
            return panel.CACHE/"year"/f"{symbol}-{which}.npz"
        return panel.loc(group,symbol,which)
    if not path(-1).is_file():
        return None
    with np.load(path(-1)) as z:
        if z["t"][-1]!=date(m):
            return None
        b,t=z["b"][-372:],z["t"][-372:]
    if path(0).is_file():
        with np.load(path(0)) as z:
            b=np.vstack([b,z["b"]])
            t=np.r_[t,z["t"]]
    with np.load(path(-4)) as z:
        u=panel.scale(z["b"])
    assert np.all(np.diff(t)==300)
    return b,t,u


def restore(group):
    meta,truth=proof(group)
    clock=np.unique(truth["t"]).astype("i8")
    mnames=clock.astype("datetime64[s]").astype("datetime64[M]").astype(str)
    rows=[]
    err=[]
    for j,name in enumerate(meta["assets"]):
        ix=np.flatnonzero(truth["asset"]==j)
        settled=truth["t"][ix]
        for m in meta["months"]:
            active=clock[mnames==m]
            keep=active[np.isin(active,settled)]
            if len(keep)==len(active) and not (m==meta["months"][0] and j==0):
                continue
            raw=boundary(group,name,m)
            if raw is None:
                assert len(keep)==0
                continue
            b,t,u=raw
            assert np.array_equal(keep,active[active+3900<=t[-1]])
            def one(stamp):
                end=int(np.searchsorted(t,stamp))+1
                assert t[end-1]==stamp
                return score(group,m,b[:end],t[:end],u)
            if len(keep):
                test=one(keep[-1])
                pos=ix[np.searchsorted(settled,keep[-1])]
                err.extend(abs(p-float(truth[k][pos])) for k,p in test.items())
            for stamp in active[(active<=t[-1])&(active+3900>t[-1])]:
                out=dict(t=int(stamp),asset=j,symbol=name,**one(stamp))
                rows.append(out)
                print(group,name,np.datetime64(int(stamp),"s"),"pending",flush=True)
    print(group,len(rows),"pending, max absolute error on adjacent settled controls",max(err),flush=True)
    return sorted(rows,key=lambda x:(x["t"],x["asset"])),max(err)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",nargs="+",choices=("client","cohort","early"))
    path=HERE/"records/pending.json"
    items=json.loads(path.read_text()) if path.is_file() else {}
    for g in p.parse_args().group:
        items[g],error=restore(g)
        path.write_text(json.dumps(items,indent=2,allow_nan=False)+"\n")
