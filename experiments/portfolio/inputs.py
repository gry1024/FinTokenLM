"""Gather frozen risk probabilities and past-only calibration moments by fold."""
from core import *
FIELD=next(p for p in (Path(os.environ.get("PORTFOLIO_FIELD",ROOT)),*ROOT.parents,
                       *(r/"field" for r in ROOT.parents)) if (p/"context"/"readout.py").is_file())
sys.path.insert(0,str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
from context.learn import PATH as COMBO, vocab, load, interval, producers
from context.readout import trainset, PRIOR
from engine.market import CACHE,GATE
from engine.codec import GRID, predicted_cdf, AT
from engine.risk_budget import moments
from study.evidence import inputs

def training_laws(period):
    # Same fitting sample and five-minute cadence as context.readout.
    x=trainset(period,vocab(period),load(period))
    y=x["y"][:,0].astype(float)
    p=y>1
    coeff={}
    for suffix,v in (("main",y),("cap",y.clip(max=4))):
        coeff["train_"+suffix]=np.array([[v[p==k].mean(),np.mean(v[p==k]**2)] for k in (False,True)])
    coeff.update(train_n=np.asarray(len(y)),train_event=np.asarray(p.sum()),
                 train_max=np.asarray(y.max()),train_min=np.asarray(y.min()))
    # Means for the native symbol reader. These do not alter any probability model.
    def stats(code,k,prior=0,base=None):
        cnt=np.bincount(code,minlength=k)
        values=np.column_stack([np.bincount(code,weights=q,minlength=k) for q in (y,y**2,p)])
        if base is None: base=np.tile([y.mean(),np.mean(y**2),p.mean()],(k,1))
        return np.divide(values+prior*base,(cnt[:,None]+prior),out=base.copy(),where=cnt[:,None]+prior>0)
    rid=x["past"].astype("i")
    table={"R":stats(rid,32)}
    for name,key in CODES.items():
        if name=="R": continue
        code=rid*32+x[key.split("+")[1]]
        table[name]=stats(code,1024,PRIOR,np.repeat(table["R"],32,axis=0)).reshape(32,32,3)
    return coeff,table

def read_panel(period):
    arrays=period=="blind"
    coeff,table=training_laws(period)
    store=CACHE/"evaluation"/period
    z={**coeff}
    with np.load(store/"client.npz") as d:
        z.update(t=d["t"],assets=d["assets"],y=d["y"].astype(float),net=d["net"].astype(float),
                 prev=d["rv_hour"].astype(float))
        u=d["u"]
        z["gate"]=np.broadcast_to(u[:,0]*GATE,z["y"].shape)
        for name,field in LAWS.items():
            z["p_"+name]=d["p__"+field]
    with np.load(store/"client-diagnostics.npz") as d:
        for name,field in LAWS.items():
            if "weight__"+field in d: z["native_"+name]=d["weight__"+field]
    def match(d,asset="assets",multi=False):
        assert np.array_equal(d["t"],z["t"]) and np.array_equal(d[asset],z["assets"])
        q=d["y"][...,0] if multi else d["y"]
        if not np.allclose(z["y"],q,rtol=2.e-5,atol=2.e-5):
            raise ValueError(f"label mismatch {period}: {np.max(np.abs(q-z['y']))}")
    with np.load(COMBO/period/"client.npz") as d:
        match(d,multi=True)
        for name,field in CODES.items():
            prob=d["risk__"+field]
            key=tuple(d[key] for key in field.split("+"))
            m,s,check=table[name][key].transpose(2,0,1)
            if not np.allclose(check,prob,atol=1e-6):
                raise ValueError("training window does not reproduce frozen probabilities")
            z["p_"+name]=prob
            z["native_"+name]=position(m,s).astype("f")
    sequence=CACHE/"language"/"score"/"blind.npz" if arrays else store/"client-transformer.npz"
    with np.load(sequence) as d:
        match(d,"symbols" if arrays else "assets")
        for name,field in NETWORK.items():
            prob=d[field if arrays else "p__"+field]
            params=d[field+"_pars" if arrays else "pars__"+field]
            survival=predicted_cdf(params)
            assert np.allclose(survival[:,AT].reshape(len(z["assets"]),-1).T,prob,atol=2.e-6)
            m,s=moments(GRID,survival)
            z["native_"+name]=position(m,s).reshape(len(z["assets"]),-1).T.astype("f")
            z["p_"+name]=prob
    records=[]
    for i,asset in enumerate(z["assets"]):
        b,t,units=inputs(period,"client",str(asset))
        ix=np.searchsorted(t,z["t"])
        assert (t[ix]==z["t"]).all() and (t[ix+13]==z["t"]+3900).all()
        assert np.allclose(u[i],units)
        gate=GATE*units[0]
        ix72=ix[:,None]+np.arange(-71,1)
        hist=b[ix72,11]
        dual=np.maximum(np.linalg.norm(hist[:,-12:],axis=1)/units[0],.10)**.7
        dual*=np.maximum(np.linalg.norm(hist,axis=1)/np.sqrt(6)/units[0],.10)**.3
        # 0 is the five-minute buffer, 1..12 are the scored blocks. At the end of a
        # month retain the remaining eleven 5m strips only for a delayed liquidation.
        tape=b[ix[:,None]+np.arange(1,14)]
        tail=b[ix[-1]+14:ix[-1]+25]
        assert len(tail)==11 and t[ix[-1]+24]==z["t"][-1]+7200
        r=dict(dual=dual/GATE)
        for name,j in (("ret",0),("width",1),("amount",5),("close_location",10),("rv",11)):
            r[name]=tape[...,j]
            r["exit_"+name]=tail[:,j]
        for pre in ("","exit_"):
            # COLUMNS[10] = 2 log(close/low) / log(high/low) - 1.
            loc=r.pop(pre+"close_location")
            if np.max(abs(loc))>1.000001:
                raise ValueError("inconsistent within-block close position")
            r[pre+"from_low"]=r[pre+"width"]*(1+np.clip(loc,-1,1))*.5
        records.append(r)
    for k in records[0]:
        z[k]=np.stack([a[k] for a in records],axis=1)
    assert np.allclose(z["net"],z["ret"][:,:,1:].sum(2),atol=.0001)
    assert np.allclose(z["y"],np.linalg.norm(z["rv"][:,:,1:],axis=2)/z["gate"],rtol=2e-5,atol=1e-6)
    return z

def main():
    paths=sys.argv[1:] or PERIODS+["blind"]
    for p in paths:
        if p not in PERIODS+["blind"]: raise ValueError(p)
        f=CACHE_LOCAL/(p+".npz")
        if f.is_file():
            with np.load(f) as check:
                if "from_low" in check: continue
        z=read_panel(p)
        np.savez_compressed(f,**z)
        note(p,z["y"].shape,z["train_n"],z["train_main"].round(3),round(float(z["train_max"]),2))
        del z
if __name__=="__main__":
    main()
