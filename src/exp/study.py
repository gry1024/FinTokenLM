"""A dense rolling panel for probability calibration and word transfer, wholly before December."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import CACHE,BASE,GATE,save,utc
from engine.law import *
from exp.panel import Panel
from exp.distill import fit,torch
from exp.trial import score,brief
from threadpoolctl import threadpool_limits
D=CACHE/'fields/dense.npz'
RESULT=CACHE/'fields/dense_runs'
RESULT.mkdir(exist_ok=True,parents=True)
SEEDS=(90,127,337)
def one(p,mode,tr,mask,tag,settings,rep=3):
    out=RESULT/(tag+'-'+mode+'.npz')
    if out.exists():return np.load(out)['z']
    allparams=[];nets=[]
    for seed in SEEDS[:rep]:
        net=fit(p,tr,mode,seed=seed,**settings)
        z=np.vstack([infer(net,p.X[j],p.names) for j in np.array_split(np.where(mask)[0],4)])
        allparams.append(z)
        nets.append(net)
    out.with_suffix('.json').write_text(json.dumps(nets))
    save(out,z=np.array(allparams))
    return np.array(allparams)

def describe(z,y,mask,n,core,tag):
    a=z[:,mask,:]
    probs=survival(a,np.log(GATE)).mean(0)
    brief(tag,score(probs,y[mask]>GATE,n,core[mask]))
    u=1-survival(a,np.log(y[mask].clip(.001))).mean(0)
    print(tag,'coverage',' '.join(f'{(u<v).mean():.4f}' for v in [.50,.9,.95,.99]),flush=True)

def run(p,modes,tr,cal,d,tag,settings,rep=3):
    keep=cal|d
    ev=d[keep]&(p.time[keep]%3600==0)
    print(tag,settings,tr.sum(),cal.sum(),ev.sum(),flush=True)
    for mode in modes:
        z=one(p,mode,tr,keep,tag,settings,rep)
        describe(z,p.Y[keep,0],ev,p.a,p.core[keep],tag+'-'+mode)

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        p=Panel(D)
        w,r,d=p.fold()
        tr=p.between('2026-09-01','2026-10-22')
        cal=p.between('2026-10-22','2026-11-05')
        for tag,mode,cfg in [('a','stable physical har kcompact klean latent',dict(epochs=4,width=32,drop=.25,coef=1.)),
                              ('b','stable physical har kcompact klean latent',dict(epochs=7,width=32,drop=.32,coef=2.)),
                              ('c','stable physical latent',dict(epochs=5,width=24,drop=.27,coef=0.))]:
            run(p,mode.split(),tr,cal,d,tag,cfg)

