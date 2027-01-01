"""Regenerate December reference ranks with the local workstation readers, CPU only."""
from pathlib import Path
import os, sys, time
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from engine.fields import series
from engine.market import GATE, BASE, utc
from language.stream import LENGTH, features
from language.tape import prepare,clock
from language.lexicon import Lexicon
from language.fit import ckpt,read,SEEDS
from language.model import mix
from language.generate import Generator,aggregate
from language.reading.build import law
from language.reading import ranks

ASSETS = sorted(BASE)
DAY = utc("2026-12-31")
TIMES = np.arange(DAY-ranks.WINDOW*ranks.DAY,DAY-3899,3600)


def prepare_data(lex):
    ids,ac,scale,norm = [],[],[],[]
    for asset in ASSETS:
        b,t,u = series(asset,"senders")
        x,k,a,c = prepare(b,t,u)
        f = features(dict(x=x,k=k,a=a,c=c,t=t),lex)
        ids.append(f["ids"][:,:4])
        ac.append(f["ac"][:,0])
        scale.append(u[0])
        norm.append(b[:,11]/u[0])
    return (t,np.asarray(norm),np.array(scale),torch.tensor(np.stack(ids),dtype=torch.long),
            torch.tensor(np.stack(ac)))


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    lex = Lexicon()
    nets = {name:[read(ckpt(name,"fit",s),"cpu").eval() for s in SEEDS]
            for name in ("word","base")}
    t,norm,units,ids,ac = prepare_data(lex)
    cal = torch.tensor(clock(t))
    @torch.inference_mode()
    def one(origin,name):
        origin = int(origin)
        i = int(np.searchsorted(t,origin))
        assert t[i]==origin and t[i+13]==origin+3900
        hist = slice(i+1-LENGTH,i+1)
        xt = dict(ids=ids[:,hist],cal=cal[None,hist].expand(len(ASSETS),-1,-1))
        ct = torch.tensor(clock(origin+np.arange(1,14)*300))[None].expand(len(ASSETS),-1,-1)
        previous = np.linalg.norm(norm[:,i-11:i+1],axis=1)/GATE
        all_paths,theta = [],[]
        for model,seed in zip(nets[name],SEEDS):
            if name=="word":
                hidden,_ = model.encoder(xt)
                assert model.scale==0
                theta.append(mix(model.hour(hidden[:,-1]),ac[:,i],True).numpy())
            generator = Generator(model,lex,origin+seed)
            _,blocks = generator.sample(xt,ct,draws=128)
            all_paths.append(aggregate(blocks).numpy()[:,:,0])
        x = np.concatenate(all_paths,axis=1).astype("d")/GATE
        actual = np.linalg.norm(norm[:,i+2:i+14],axis=1)/GATE
        row = {name:ranks.bins(ranks.percentile(x,actual)),
               name+"_seed":(x.reshape(len(ASSETS),3,128)>1).sum(2).astype("u1"),
               name+"_interval":np.quantile(x,ranks.LEVELS,axis=1).T.astype("f")}
        if name=="word":
            params = np.stack(theta,axis=1)
            row.update(direct=ranks.bins(law(params,np.log(np.maximum(1e-30,actual*GATE)))),
                       p=(1-law(params,np.full(len(actual),np.log(GATE)))).astype("f"),
                       previous=previous.astype("d"),actual=actual.astype("d"))
        return row

    start = time.monotonic()
    dump = {}
    progress = HERE/"progress.npz"
    if progress.exists():
        with np.load(progress) as z:
            dump = {k:list(z[k]) for k in z.files}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for branch in ("word","base"):
            pos = len(dump.get(branch,[]))
            for j in range(pos,len(TIMES),16):
                for item in pool.map(lambda t:one(t,branch),TIMES[j:j+16]):
                    for k,v in item.items():
                        dump.setdefault(k,[]).append(v)
                print(branch,len(dump[branch]),"of",len(TIMES),round(time.monotonic()-start,1),"seconds",flush=True)
                if j%64==0 or len(dump[branch])==len(TIMES):
                    np.savez_compressed(progress,**{k:np.stack(v) for k,v in dump.items()})
    np.savez_compressed(HERE/"december.npz",t=TIMES,assets=ASSETS,units=units,
                        **{k:np.stack(v) for k,v in dump.items()})
    progress.unlink()


if __name__=="__main__":
    run()

