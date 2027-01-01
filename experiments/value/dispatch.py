"""A frozen ticket book, with no outcome as an input to priorities."""
from pathlib import Path
import sys,os
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
FIELD=next(p for p in [Path(os.environ.get("QL_FIELD",ROOT)),*ROOT.parents,*(p/"field" for p in ROOT.parents)]
    if (p/"cohort"/"panel.py").exists() and (p/"language"/"model.py").exists())
sys.path.insert(0,str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
import numpy as np
from engine.market import CACHE,GATE
from engine.codec import predicted_cdf,quantile
from cohort import panel
from exp.window import calendar,date,PERIODS
from language.lexicon import Lexicon
from shift.source import names

ARCHIVE={"W":"word","IPD":"base","X":"raw","XW":"raw_word","K":"candle","ratio":"ratio"}
ARMS=(*ARCHIVE,"prior","dual","TWAP","all_fast")
SIZE=240.
LEVELS=("slow","even","fast")
# Absolute t-value fractions per five-minute slice. Later prices do not set order sizes.
PIECES=np.array([[10]*6+[30]*6,[20]*12,[30]*6+[10]*6])/SIZE


def forecasts(kind,month):
    client=kind=="client"
    p= CACHE/f"evaluation/{month}/client-transformer.npz" if client else panel.store(kind)/month/"v1.npz"
    q= CACHE/f"same_price/{month}/client.npz" if client else panel.store(kind)/month/"same.npz"
    with np.load(p) as first,np.load(q) as second:
        ts=first["t"]; symbols=first["assets"]
        if not (np.array_equal(ts,second["t"]) and np.array_equal(symbols,second["assets"])
                and np.array_equal(symbols,names(kind))):
            raise ValueError("roster or timestamps changed")
        risk={key:first["p90__"+v].astype("f4") for key,v in ARCHIVE.items() if key!="ratio"}
        if client:
            law=predicted_cdf(second["pars__ratio"])
            risk["ratio"]=quantile(law,.90).reshape(len(symbols),len(ts)).T.astype("f4")
        else:
            risk["ratio"]=second["p90__ratio"].astype("f4")
    return ts,symbols,risk


def prefix(kind,m,b,t,u):
    """On disappearing tapes there may be t but no t+65. Use only the t-prefix."""
    import torch
    from language.stream import LENGTH,WARM,features
    from language.tape import prepare
    from language.model import Model,mix
    from study.calendar_training import SEEDS
    from context.levels import infer
    torch.set_num_threads(1)
    lex=panel.lexicon(kind,m)
    tail=LENGTH+WARM
    x,k,a,c=prepare(b[-tail:],t[-tail:],u)
    h=features(dict(x=x,k=k,a=a,c=c,t=t[-tail:]),lex)
    tensors={key:torch.tensor(h[key][-LENGTH:][None],dtype=torch.long if key=="ids" else torch.float32)
            for key in ("x","k","cal","ids","ac")}
    values={}
    codes=infer(panel.specs(kind,m)["ratio"],x)[0]
    with torch.inference_mode():
        for arm,label in ARCHIVE.items():
            loc=panel.home(kind)
            folder=(loc/"same_price"/m) if label=="ratio" else (loc/"walk"/m/"sequence")
            data=tensors
            if label=="ratio":
                data=dict(tensors)
                data["ids"]=data["ids"].clone()
                data["ids"][0,:,3]=torch.tensor(codes[-LENGTH:],dtype=torch.long)
            net=Model(lex,"word" if label=="ratio" else label).eval()
            params=[]
            for seed in SEEDS:
                state=torch.load(folder/f"{label}-{seed}.pt",map_location="cpu",weights_only=True)
                net.load_state_dict(state["params"])
                z,_=net.encoder(data)
                params.append(mix(net.hour(z[:,-1]),data["ac"][:,-1,net.scale],True).numpy())
            values[arm]=np.float32(quantile(predicted_cdf(np.stack(params)),.9)[0])
    return values


def series(kind,s,m):
    if kind=="client":
        return calendar(s,m)
    if not panel.loc(kind,s,m).exists():
        return None
    # Keep a month with a known t but <65 minutes remaining, even at its first hour.
    before,stamp=panel.monthfile(kind,s,str(np.datetime64(m,"M")-1))
    raw,t=panel.monthfile(kind,s,m)
    original,_=panel.monthfile(kind,s,str(np.datetime64(m,"M")-4))
    return np.vstack((before[-372:],raw)),np.r_[stamp[-372:],t],panel.scale(original)


def riskbook(kind,month):
    t,assets,signals=forecasts(kind,month)
    risk=np.zeros((len(t),len(assets),len(ARMS)))
    visible=np.zeros(risk.shape[:2],bool)
    complete=np.zeros_like(visible)
    cap=np.zeros(len(assets))
    for j,s in enumerate(assets):
        raw=series(kind,s,month)
        if raw is None:
            continue
        b,stamp,u=raw
        where=np.searchsorted(stamp,t)
        ok=where<len(stamp)
        ix=where[ok]
        if not np.array_equal(stamp[ix],t[ok]) or np.any(np.diff(stamp)!=300):
            raise ValueError("gap in pre-issue tape")
        visible[:,j]=ok
        complete[:,j]=where+13<len(stamp)
        cap[j]=u[0]*GATE
        for h in np.flatnonzero(ok & ~complete[:,j]):
            end=where[h]+1
            replay=prefix(kind,month,b[:end],stamp[:end],u)
            for k,v in replay.items():
                signals[k][h,j]=v
        for n,k in enumerate(ARCHIVE):
            if not np.isfinite(signals[k][ok,j]).all():
                raise ValueError("missing forecast for visible issue")
            risk[ok,j,n]=signals[k][ok,j].astype("d")*cap[j]
        rv=b[:,11]
        recent=np.linalg.norm(rv[ix[:,None]-np.arange(12)],axis=1)
        long=np.linalg.norm(rv[ix[:,None]-np.arange(72)],axis=1)/np.sqrt(6)
        risk[ok,j,ARMS.index("prior")]=recent
        risk[ok,j,ARMS.index("dual")]=np.maximum(recent,.1*u[0])**.7*np.maximum(long,.1*u[0])**.3
    return dict(t=t,assets=assets,scores=risk,visible=visible,complete=complete,cap=cap)


def schedule(assets,scores,visible):
    """No access here to completeness, outcomes, or future liquidity."""
    t,n,a=scores.shape
    groups=n//16
    action=np.ones((t,n,a),"i1")
    rank=np.zeros_like(action)
    for team in range(groups):
        members=np.arange(team,n,groups)
        order=members[np.argsort(assets[members])]
        view=visible[:,order]
        r=np.argsort(np.argsort(np.where(view[:,:,None],-scores[:,order],np.inf),
                axis=1,kind="stable"),axis=1).astype("i1")
        count=view.sum(1)[:,None,None]
        plan=np.where(r<count//2,2,np.where(r>=(count+1)//2,0,1))
        action[:,order]=np.where(view[:,:,None],plan,1)
        rank[:,order]=np.where(view[:,:,None],r+1,0)
    action[:,:,ARMS.index("TWAP")]=1
    action[:,:,ARMS.index("all_fast")]=2
    return action,rank
