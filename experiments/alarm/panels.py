"""Read the frozen history/December client arrays. Never open other groups."""
from pathlib import Path
import os
import numpy as np
from desk import MODELS

ROOT = Path(__file__).resolve().parents[2]
YEAR = [str(np.datetime64("2025-08","M")+i) for i in range(12)]
GROUPS = {"history":YEAR, "blind":["blind"]}
ARCHIVE = Path(os.environ.get("PORTFOLIO_CACHE",ROOT.parent/"portfolio"/"cache"))


def fold(period):
    if not (ARCHIVE/(period+'.npz')).exists():
        return read_field(period)
    with np.load(ARCHIVE/(period+".npz")) as z:
        keys = ("t","assets","y","rv","gate","prev","dual")
        return {k:z[k] for k in (*keys,*("p_"+s for s in MODELS))}


def read(group):
    parts=[fold(period) for period in GROUPS[group]]
    out={}
    for key in parts[0]:
        if key=="assets":
            out[key]=parts[0][key]
            assert all(np.array_equal(out[key],p[key]) for p in parts)
        else:
            out[key]=np.concatenate([p[key] for p in parts])
    return out


def read_field(period):
    """Direct adapter if the optional local portfolio cache is absent."""
    import sys
    sys.dont_write_bytecode=True
    base=next(v for v in (Path(os.environ.get("ALARM_FIELD",ROOT)),
              *ROOT.parents,*(r/"field" for r in ROOT.parents)) if (v/"study"/"evidence.py").is_file())
    sys.path.insert(0,str(base))
    for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(base) / _sub)) if (Path(base) / _sub).is_dir() else None
    from study.evidence import inputs
    from engine.market import CACHE,GATE
    if period not in YEAR+["blind"]:
        raise ValueError(period)
    store=CACHE/"evaluation"/period
    codes={"R":"past","R+W":"past+word","R+vol":"past+vol"}
    network={"T-W":"word","T-IPD":"base","T-XW":"raw_word","T-X":"raw","T-K":"candle"}
    with np.load(store/"client.npz") as z:
        out={"t":z["t"],"assets":z["assets"],"y":z["y"].astype(float),
             "prev":z["rv_hour"].astype(float)}
        out["gate"]=np.broadcast_to(z["u"][:,0]*GATE,out["y"].shape)
        for key in ("candle","har","simple","trade"):
            out["p_"+key]=z["p__"+key]
    with np.load(CACHE/"combination"/period/"client.npz") as z:
        assert np.array_equal(z["t"],out["t"]) and np.array_equal(z["assets"],out["assets"])
        for name,field in codes.items():
            out["p_"+name]=z["risk__"+field]
    dec=period=="blind"
    path=CACHE/"language"/"score"/"blind.npz" if dec else store/"client-transformer.npz"
    with np.load(path) as z:
        assert np.array_equal(z["t"],out["t"])
        assert np.array_equal(z["symbols" if dec else "assets"],out["assets"])
        for name,field in network.items():
            out["p_"+name]=z[field if dec else "p__"+field]
    rv=[];dual=[]
    for sym in out["assets"]:
        b,t,u=inputs(period,"client",str(sym))
        i=np.searchsorted(t,out["t"])
        assert np.array_equal(t[i],out["t"]) and np.array_equal(t[i+13],out["t"]+3900)
        rv.append(b[i[:,None]+np.arange(1,14),11])
        hist=b[i[:,None]+np.arange(-71,1),11]
        s=np.maximum(np.linalg.norm(hist[:,-12:],axis=1)/u[0],.10)**.7
        s*=np.maximum(np.linalg.norm(hist,axis=1)/np.sqrt(6)/u[0],.10)**.3
        dual.append(s/GATE)
    out["rv"]=np.stack(rv,axis=1)
    out["dual"]=np.stack(dual,axis=1)
    return out
