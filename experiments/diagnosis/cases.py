"""Recover only the two archived BTC calls and the two November KAVA origins."""
from pathlib import Path
import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np
import json
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
OUT.mkdir(exist_ok=True)
RAW=HERE/"archive"
FIELD=HERE.parent
sys.path.insert(0,str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
from language.lexicon import Lexicon
from language.dataset import one,SOURCE
from language.tape import prepare,GATE
from engine.market import blocks,utc

BTC=(1797968700,1797969000)
KAVA=(1794650400,1794654000)

def iso(t):
    return datetime.fromtimestamp(int(t),timezone.utc).strftime("%Y-%m-%d %H:%M")

def write(file,x):
    (OUT/file).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=1)+"\n")

def audit_lexicon(lex):
    # Scope restricted to closed blocks within September. The 00:00 start stamp is excluded.
    rows=[[] for _ in range(48)]
    for sym in SOURCE:
        d=one("dev",sym)
        use=(d["t"]>utc("2026-09-01"))&(d["t"]+3900<=utc("2026-10-01"))
        code=d["c"][use,0];v=d["a"][use,0]
        for k in np.unique(code):
            rows[k].append(v[code==k])
        del d
    data={}
    for k,parts in enumerate(rows):
        x=np.concatenate(parts) if parts else np.array([])
        data[f"i{k}"]=np.sort(x)
    np.savez_compressed(OUT/"donors.npz",**data)
    write("support.json",[dict(intensity=k,n=len(data[f"i{k}"]),
            decoder_q=lex.d["amp"][k,[0,31,63]].tolist()) for k in range(48)])

def btc_data(origin,lex,full):
    if origin not in BTC:
        raise ValueError("only archived origins")
    with np.load(RAW/f"{origin}.call") as f:
        old=f["input"][:,:8];scale=f["scale"]
        old_p90=np.quantile(np.sqrt(f["ordered"][:,1:,1].sum(1))*scale[0],.9)
        assert int(f["origin"])==origin
    with np.load(RAW/f"{origin}.truth") as f:
        obs=f["grid"][:,:8]
    assert np.allclose(old[-1],obs[0])
    old_grid=np.vstack([old,obs[1:]])
    d=one("dev","BTC")
    u=d["u"];del d
    assert np.allclose(u,scale)
    check=dict(archived_p90=float(old_p90),archive_length=len(old),archive_targets=len(obs)-1)
    g=old_grid
    if full:
        paths=RAW
        values=[]
        for day in ("21","22"):
            with np.load(paths/f"BTC-2026-12-{day}-cells.npz") as f:
                cells=f["g"][:,:8]
                values.append(cells[(cells[:,0]*15>=origin-25*3600)&(cells[:,0]*15<origin+3900)])
        g=np.concatenate(values)
        assert len(g)==25*240+260 and np.array_equal(g[-len(old_grid):,0],old_grid[:,0])
        err=np.abs(g[-len(old_grid):]-old_grid)
        check.update(max_error=err.max(0).tolist(),different_times=int((err[:,0]>0).sum()),
                     different_closes=int((err[:,4]>1.e-7).sum()))
        if check["different_closes"]:
            raise ValueError("exchange close differs from the archived case")
    b,t=blocks(g)
    x,k,a,c=prepare(b,t,u)
    j=np.searchsorted(t,origin)
    assert int(t[j])==origin
    return dict(x=x,k=k,a=a,c=c,u=u,t=t),j,check

def kava_data(origin):
    d=one("dev","KAVA")
    use=(d["t"]>origin-25*3600)&(d["t"]<=origin+3900)
    sub={k:(v if k=="u" else v[use]) for k,v in d.items()}
    del d
    return sub,np.searchsorted(sub["t"],origin),{}

def build(symbol,origin,lex,history=288):
    if symbol=="BTC":
        d,j,check=btc_data(origin,lex,history==288)
        season="fit"
    else:
        d,j,check=kava_data(origin)
        season="oct"
    assert j+1>=history+12 and int(d["t"][j])==origin
    sl=slice(j+1-history,j+14)
    _,_,_,w,_=lex.encode(d["x"][sl],d["k"][sl])
    tokens=np.column_stack([d["c"][sl],w])
    amp=d["a"][sl,0].astype(float)
    t=d["t"][sl]
    assert len(tokens)==history+13 and np.all(np.diff(t)==300)
    u=float(d["u"][0])
    actual=np.linalg.norm(amp[-12:])*u
    if symbol=="BTC":
        check["hour_rv"]=float(actual)
        assert abs(actual-(144.79 if origin==BTC[0] else 147.76))<.02
    tag=f"{symbol}_{origin}_{history}"
    np.savez_compressed(OUT/f"{tag}.npz",tokens=tokens,t=t,amp=amp,u=u)
    details=dict(key=tag,symbol=symbol,origin=origin,utc=iso(origin),history=history,fit=season,unit=u,
                 actual=float(actual),checks=check)
    print(tag,round(actual,3),tokens[-13:,0].tolist(),check,flush=True)
    return details

if __name__=="__main__":
    lex=Lexicon()
    full="--full" in sys.argv
    if "--donors" in sys.argv:
        audit_lexicon(lex)
    names=[]
    for asset,origins in (("BTC",BTC),("KAVA",KAVA)):
        for origin in origins:
            names.append(build(asset,origin,lex,288 if full else 132))
    write("inputs_full.json" if full else "inputs_short.json",names)
