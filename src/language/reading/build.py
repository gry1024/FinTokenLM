"""Build compact proof columns from the frozen monthly caches. No model is fitted."""
from pathlib import Path
import json, os, sys
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None

import numpy as np
from scipy.special import expit
from cohort.panel import store, retrieve, lexicon
from engine.market import GATE,iso
from language.tape import MAG
from language.reading import ranks
from language.reading.read import ARMS, GROUPS, panel

SEEDS = (47,131,509)


def law(theta, z):
    """Continuous CDF at log(volatility in the market's historical units)."""
    a,b,c,d,w = np.moveaxis(theta.astype("d",copy=False),-1,0)
    z = z[...,None]
    return ((1-w)*expit((z-a)/b)+w*expit((z-c)/d)).mean(-1)


def limits(theta, p):
    """Numerical inverse for the equally weighted mixture of three hourly heads."""
    lo = np.full(p.shape,-24.)
    hi = -lo
    h = theta[:,None,:,:].astype("d")
    for _ in range(34):
        mid = (lo+hi)*.5
        below = law(h,mid)<p
        lo,hi = np.where(below,mid,lo), np.where(below,hi,mid)
    return np.exp(.5*(lo+hi))/GATE


def observed(group,month,assets,t,a,y):
    """Oracle only, decode the true future intensity bins at both support limits."""
    table = lexicon(group,month).d["amp"].astype("d")/GATE
    blocks = np.empty((len(a),12))
    for asset in np.unique(a):
        (b,_,u),ii,when = retrieve(group,assets[asset],month)
        ix = np.flatnonzero(a==asset)
        assert np.array_equal(t[ix],when)
        blocks[ix] = b[ii[:,None]+np.arange(2,14),11]/u[0]
    assert np.allclose(y,np.linalg.norm(blocks,axis=1)/GATE,atol=1e-6)
    codes = np.where(blocks<=1e-7,0,1+np.searchsorted(MAG,blocks))
    floor,ceiling = (np.linalg.norm(op(table,axis=1)[codes],axis=1) for op in (np.min,np.max))
    concentrated = 2*np.max(blocks**2,axis=1)>np.sum(blocks**2,axis=1)
    return dict(codes=codes,blocks=blocks/GATE,lo=floor,hi=ceiling,shock=concentrated)


def sample(folder,arm,order):
    x = np.empty((len(order),3,128),dtype="f")
    for j,s in enumerate(SEEDS):
        f = folder/"paths"/f"{arm}-{s}-128.npy"
        x[order,j] = np.load(f,mmap_mode="r")[:,:,0]
    k = (x>GATE).sum(-1).astype("u1")
    rows = np.sort(x.reshape(len(x),384),axis=1).astype("d")/GATE
    return rows,k


def hourly(values,y,high,stamp):
    low,top,ninety = values.T
    marks = ((y<low).astype("u1") + 2*(y>top).astype("u1") + 4*(y>ninety).astype("u1"))
    v = [top-low,20*np.maximum(0,low-y),20*np.maximum(0,y-top)]
    tot = np.array([[np.bincount(stamp,weights=term*(high==state)) for term in v]
                    for state in (False,True)])
    return marks,tot


def selected(examples,meta,c,ix,ctx,k,values,sorted_x,forecasts,rank_table,flags):
    pred,new,_,_,direct,new_head = values
    y = c["y"][ix]
    tests = {
        "none_crossed":(y>1)&(k.sum(1)==0),
        "outside_all":(y>sorted_x[:,-1])&(y>1),
        "restored_upper":(y>pred[:,1])&(y<=new[:,1])&(y>=new[:,0]),
        "lost_upper":(y<=pred[:,1])&(y>=pred[:,0])&(y>new[:,1]),
        "restored_lower":(y<pred[:,0])&(y<=new[:,1])&(y>=new[:,0]),
        "lost_lower":(y>=pred[:,0])&(y<=pred[:,1])&(y<new[:,0]),
    }
    for key,mask in tests.items():
        if key in examples or not np.any(mask):
            continue
        j = int(np.flatnonzero(mask)[0])
        row = ix.start+j
        t,a,h = int(c["t"][row]),int(c["asset"][row]),int(c["high"][row])
        day = t-t%86400
        weights = ranks.today(day,c["t"],c["asset"],c["high"],rank_table,len(meta["assets"]))[a,h]
        p,grades = ranks.read(weights[None,:],forecasts[row:row+1,0])
        examples[key] = dict(utc=iso(t),t=t,asset=meta["assets"][a],previous=c["previous"][row],
            y=y[j],seed=k[j].tolist(),p=forecasts[row,0],p_adj=p[0],p_direct=forecasts[row,2],
            thresholds=ranks.LEVELS.tolist(),ar=pred[j].tolist(),ar_adj=new[j].tolist(),
            direct=direct[j].tolist(),direct_adj=new_head[j].tolist(),flags=int(flags[j]),
            true_i=ctx["codes"][j].tolist(),true_steps=ctx["blocks"][j].tolist(),
            true_i_range=[ctx["lo"][j],ctx["hi"][j]],grades=grades[0].tolist(),
            paths=np.round(sorted_x[j],7).tolist(),cdf=np.round(weights,8).tolist())


def build(group):
    c,p,start,meta = panel(group)
    assets = meta["assets"]
    t,a,h = (c[k] for k in ("t","asset","high"))
    rank = np.zeros((len(ARMS),len(t)),dtype="u1")
    output = dict(flags=[],seed=[],miss=[],total=[])
    examples = {}
    for m in meta["months"][5:]:
        folder = store(group)/m
        date = np.datetime64(m,"M")
        begin,end = np.searchsorted(t,np.array([date,date+1],dtype="datetime64[s]").astype("i8"))
        ix = slice(begin,end)
        y = c["y"][ix]
        order = np.argsort(a[ix],kind="stable")
        x,k = sample(folder,"word",order)
        z,base_k = sample(folder,"base",order)
        with np.load(folder/"v1.npz") as v:
            pos = np.where(np.isfinite(v["y"]))
            assert np.array_equal(v["t"][pos[0]],t[ix]) and np.array_equal(pos[1],a[ix])
            theta = v["params__word"][pos]
        assert np.allclose(k.sum(1)/384,p[ix,0]) and np.allclose(base_k.sum(1)/384,p[ix,1])
        assert np.allclose(1-law(theta,np.full(len(y),np.log(GATE))),p[ix,2],atol=2e-6)
        for j,u in enumerate((x,z)):
            rank[j,ix] = ranks.bins(ranks.percentile(u,y))
        rank[2,ix] = ranks.bins(law(theta,np.log(np.maximum(y*GATE,1e-30))))
        if begin<start:
            continue
        values = []
        for j,u in enumerate((x,z,None)):
            _,grade = ranks.walk(t,a,h,rank[j],p[:,j],begin,end)
            both = np.column_stack((np.broadcast_to(ranks.LEVELS,grade.shape),grade))
            bounds = limits(theta,both) if u is None else ranks.intervals(u,both,ordered=True)
            values.extend(np.split(bounds,2,axis=1))
        _,stamp = np.unique(t[ix],return_inverse=True)
        miss,tot = zip(*(hourly(v,y,h[ix],stamp) for v in values))
        info = observed(group,m,assets,t[ix],a[ix],y)
        floor = info["lo"]
        bits = [y>x[:,-1],floor>1,info["hi"]<=1,floor>x[:,-1],info["shock"],
                floor>values[0][:,1],info["codes"].max(1)==47]
        flags = np.packbits(np.stack(bits),axis=0,bitorder="little")[0]
        output["miss"].append(np.stack(miss))
        output["total"].append(np.stack(tot))
        output["flags"].append(flags)
        output["seed"].append(k.T)
        selected(examples,meta,c,ix,info,k,values,x,p,rank[0],flags)
        print(group,m,len(y),flush=True)
    out = {k:np.concatenate(v,axis=-1) for k,v in output.items()}
    out["total"] = out["total"].astype("f")
    out["seed"] = out["seed"].T.copy()
    np.savez_compressed(HERE/(group+".npz"),ranks=rank,**out)
    return examples


if __name__=="__main__":
    records = {g:build(g) for g in GROUPS}
    (HERE/"examples.json").write_text(json.dumps(records,allow_nan=False,separators=(",",":"))+"\n")

