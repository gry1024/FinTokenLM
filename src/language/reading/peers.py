"""Independent raw-trade and candle rank tables for the same reference month."""
from pathlib import Path
import json,os,sys
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from engine.market import GATE, BASE
from language.reading import freeze, ranks

ARMS = ("raw","candle")
DAY = freeze.DAY


def regenerate():
    """Requires only the sender tapes and the archived direct heads. No sampling."""
    import torch
    from engine.fields import series
    from language.stream import LENGTH, features
    from language.tape import prepare
    from language.lexicon import Lexicon
    from language.fit import ckpt,read,SEEDS
    from language.model import mix
    from language.reading.build import law
    torch.set_num_threads(2)
    lex = Lexicon()
    assets = sorted(BASE)
    times = np.arange(DAY-ranks.WINDOW*ranks.DAY,DAY-3899,3600)
    features_by_asset, past, actual, units = [],[],[],[]
    for s in assets:
        b,t,u = series(s,"senders")
        ix = np.searchsorted(t,times)
        assert np.array_equal(t[ix+13],times+3900)
        x,k,a,c = prepare(b,t,u)
        f = features(dict(x=x,k=k,a=a,c=c,t=t),lex)
        features_by_asset.append({key:f[key] for key in ("ids","x","k","cal","ac")})
        v = b[:,11]/u[0]
        past.append(np.linalg.norm(v[ix[:,None]+np.arange(-11,1)],axis=1)/GATE)
        actual.append(np.linalg.norm(v[ix[:,None]+np.arange(2,14)],axis=1)/GATE)
        units.append(u[0])
    z = {key:torch.as_tensor(np.stack([f[key] for f in features_by_asset]),
                     dtype=torch.long if key=="ids" else None)
         for key in features_by_asset[0]}
    y = np.asarray(actual).T
    result = dict(t=times,assets=assets,units=units,active=np.asarray(past).T>1)
    with torch.inference_mode():
        for name in ARMS:
            models = [read(ckpt(name,"fit",s),"cpu").eval() for s in SEEDS]
            pars = []
            for j,i in enumerate(ix):
                sl = slice(i+1-LENGTH,i+1)
                hist = {k:z[k][:,sl] for k in ("ids","cal",models[0].xkey)}
                args = []
                for model in models:
                    hidden,_ = model.encoder(hist)
                    args.append(mix(model.hour(hidden[:,-1]),z["ac"][:,i,model.scale],True).numpy())
                pars.append(np.stack(args,axis=1))
                if j%128==0:
                    print(name,j+1,"of",len(ix),flush=True)
            theta = np.stack(pars)
            result[name] = ranks.bins(law(theta,np.log(np.maximum(1.e-30,y*GATE))))
            result["p_"+name] = (1-law(theta,np.full(y.shape,np.log(GATE)))).astype("f")
    np.savez_compressed(HERE/"peers.npz",**result)


def fit(file=HERE/"peers.npz"):
    with np.load(file) as f:
        when,assets = f["t"],f["assets"].tolist()
        assert np.array_equal(when,np.arange(DAY-ranks.WINDOW*ranks.DAY,DAY-3899,3600))
        n = len(assets)
        t = np.repeat(when,n)
        a = np.tile(np.arange(n),len(when))
        high = f["active"].ravel()
        tables = {k:ranks.today(DAY,t,a,high,f[k].ravel(),n).tolist() for k in ARMS}
        return dict(cutoff=DAY,first=int(when[0]),last=int(when[-1]),origins=len(when),n=len(t),
                    assets=assets,gate_bp=(f["units"]*GATE).tolist(),levels=ranks.LEVELS.tolist(),tables=tables)


def load(path=HERE/"peers.json"):
    return json.loads(Path(path).read_text(encoding="utf8"))


def apply(table,pack):
    """Use exactly the same grid convention as the direct word reader."""
    data = {k:pack[k] for k in ("origin","assets","state","units")}
    rows = None
    for key,coef in table["tables"].items():
        head = freeze.apply(dict(table,tables={"direct":coef}),dict(data,word=pack[key]))
        if rows is None:
            rows = head
        for dst,item in zip(rows,head):
            dst[key] = item.pop("direct")
    return rows


if __name__=="__main__":
    if "--fit" in sys.argv:
        regenerate()
    table = fit()
    if "--emit" in sys.argv:
        (HERE/"peers.json").write_text(json.dumps(table,allow_nan=False,separators=(",",":"))+"\n")
    print(table["n"],table["assets"],table["levels"])
    file = freeze.ROOT/"data/live"/"language"/"pred"/"1798711200.npz"
    with np.load(file) as pack:
        print(json.dumps(apply(table,pack)[3],indent=2))

