"""Adapters to field. Only the explicit run(group) caller chooses a data set."""
import numpy as np
from engine.market import CACHE,GATE
from cohort import panel
from study.evidence import inputs
from .logic import group,rosters

NETS={"T-W":"word","T-IPD":"base","T-X":"raw","T-XW":"raw_word","T-K":"candle"}
TABLES={"R":"past","R+W":"past+word","R+vol":"past+vol"}


def forecast_prefix(kind,month,b,t,u):
    """Restore a final issued forecast using a prefix ending exactly at t.

    No dummy future, next label, or backfill. The saved direct hour head
    takes the final hidden state and its causal scale only.
    """
    import torch
    from language.stream import LENGTH,WARM,features
    from language.tape import prepare
    from language.model import Model,mix
    from engine.codec import predicted_cdf,AT
    from context.levels import infer
    from study.calendar_training import SEEDS
    torch.set_num_threads(1)
    length=LENGTH+WARM
    if len(b)<length or len(t)!=len(b) or np.any(np.diff(t[-length:])!=300):
        raise ValueError("incomplete causal prefix")
    lex=panel.lexicon(kind,month)
    rules=panel.specs(kind,month)
    curves=panel.arrays(kind,month)["risk"]
    stamp=t[-length:]
    x,k,a,c=prepare(b[-length:],stamp,u)
    series=features(dict(x=x,k=k,a=a,c=c,t=stamp),lex)
    r=int(infer(rules["past"],x[-1:])[0][0])
    w=int(series["ids"][-1,3])
    vol=int(infer(rules["vol"],x[-1:])[0][0])
    out={"R":float(curves["past"][r]),"R+W":float(curves["past+word"][r,w]),
         "R+vol":float(curves["past+vol"][r,vol])}
    data={key:torch.as_tensor(series[key][-LENGTH:][None],dtype=torch.long if key=="ids" else torch.float32)
          for key in ("ids","ac","cal","x","k")}
    root=panel.home(kind)/"walk"/month/"sequence"
    with torch.inference_mode():
        for name,arm in NETS.items():
            params=[]
            for seed in SEEDS:
                model=Model(lex,arm)
                state=torch.load(root/f"{arm}-{seed}.pt",map_location="cpu",weights_only=True)
                model.load_state_dict(state["params"])
                model.eval()
                h,_=model.encoder(data)
                mean=mix(model.hour(h[:,-1]).float(),data["ac"][:,-1,model.scale],True)
                params.append(mean.numpy())
            out[name]=float(predicted_cdf(np.stack(params))[:,AT][0])
    return out


def predictions(kind,month,t,assets):
    if kind=="client":
        root=CACHE/"evaluation"/month
        a=root/"client-transformer.npz"
        b=CACHE/"combination"/month/"client.npz"
    else:
        root=panel.store(kind)/month
        a,b=root/"v1.npz",root/"context.npz"
    p={}
    for source,keys,prefix in ((a,NETS,"p__"),(b,TABLES,"risk__")):
        with np.load(source) as z:
            if not np.array_equal(z["t"],t) or not np.array_equal(z["assets"],assets):
                raise ValueError(f"original market order or time changed in {source}")
            p.update({name:z[prefix+key].astype(float) for name,key in keys.items()})
    return p


def names(kind):
    if kind=="client":
        from engine.relay import CLIENTS
        return list(CLIENTS)
    return panel.test_names(kind)


def teams(kind,month,check_prefix=False):
    """Recover the source-month data in the exact, originally enrolled order."""
    assets=np.asarray(names(kind))
    time=panel.calendar(kind,month)
    p=predictions(kind,month,time,assets)
    data=np.full((len(time),len(assets),13),np.nan)
    seen=np.zeros(data.shape[:2],bool)
    for j,name in enumerate(assets):
        if kind=="client":
            raw=inputs(month,"client",str(name))
        else:
            item=panel.retrieve(kind,str(name),month)
            # With at most 65 minutes of market data there can be no
            # eligible alert after the two in-month warm-up hours.
            if item is None:
                if np.isfinite(p["T-W"][:,j]).any():
                    raise ValueError("predictions without tape")
                continue
            raw=item[0]
        b,t,u=raw
        if np.any(np.diff(t)!=300):
            raise ValueError("missing market block")
        ix=np.searchsorted(t,time)
        visible=ix<len(t)
        if not np.array_equal(t[ix[visible]],time[visible]):
            raise ValueError("unaligned observed issue time")
        seen[:,j]=visible
        cells=ix[:,None]+np.arange(1,14)
        ok=cells<len(t)
        data[:,j][ok]=b[cells[ok],11]/(u[0]*GATE)
        paid=(ix+13)<len(t)
        if any(not np.array_equal(np.isfinite(x[:,j]),paid) for x in p.values()):
            raise ValueError(f"settled predictions incomplete for {name} {month}")
        need=np.flatnonzero(visible & ~paid & (np.arange(len(time))>=2))
        for i in need:
            end=ix[i]+1
            values=forecast_prefix(kind,month,b[:end],t[:end],u)
            for key,x in values.items():
                p[key][i,j]=np.float32(x)  # same precision as cohort Panel.dump, preserving ties
        if check_prefix and kind=="client" and j==0:
            i=int(np.flatnonzero(paid)[-1])
            end=ix[i]+1
            values=forecast_prefix(kind,month,b[:end],t[:end],u)
            for key,x in values.items():
                if abs(x-p[key][i,j])>2.e-5:
                    raise ValueError(f"prefix replay mismatch: {key} {x} vs {p[key][i,j]}")
            print("causal prefix and archived probabilities agree",name,month,flush=True)
    for j,ix in enumerate(rosters(assets)):
        yield j,group(time,assets[ix],{k:v[:,ix] for k,v in p.items()},data[:,ix,:],seen[:,ix])
