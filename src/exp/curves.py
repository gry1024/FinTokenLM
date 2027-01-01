"""One word denotes a complete monotone probability update. Controlled vocabulary experiment."""
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from exp.rank_words import prepare,source,ranks,decode,apply,gain,kmeans,S
from engine.codec import GRID,AT,predicted_cdf,twcrps
from exp.pit_source import HERE

def curves(u,w,v,n=None,prior=180):
    n=n or u.shape[1]
    c=np.zeros((len(u),len(S)))
    e=np.zeros((len(w),len(S)))
    for j in range(n):
        one=decode(v,u[:,j],prior=prior)
        c+=one[u[:,j]]/n
        e+=one[w[:,j]]/n
    return c,e

def distill(c,e,n,mode='gate'):
    weight=np.sqrt(1/(S*(1-S)).clip(.03))
    if mode=='gate':weight=1+3*((S>=.05)&(S<=.35))
    if mode=='equal':weight=np.ones_like(S)
    if mode=='top':weight=1+3*((S>=.20)&(S<=.70))
    centers,read,code=kmeans((c-S)*weight,(e-S)*weight,n)
    mat=(centers/weight)+S
    return mat,read,code

def compare(tr,ca,ev,m,n,k=12):
    z,b,u,w=source(tr,ca,ev,m,n,k)
    v=ranks(ca['rank'])
    raw=ev['p']
    for trees in (6,12):
        c,e=curves(u,w,v,trees)
        def report(key,adjust):
            a=gain(ev,adjust)
            print(f"{m:8} leaves{n:02d} trees{trees:02d} {key:<14} "+" ".join(f"{q:+.3f}" for q in a),flush=True)
        report("no_vq",apply(raw,e))
        for size in (4,8,16,32,64):
            a,read,code=distill(c,e,size)
            q=apply(raw,a,code)
            report('curve'+str(size),q)
            if size==16:
                fresh=decode(v,read,prior=1000)
                report("refit",apply(raw,fresh,code))
                print("change at .10",np.round(np.sort(a[:,13]),3),flush=True)

if __name__=="__main__":
    tr,ca,ev=prepare()
    for m,n in [('delta:2',16),('delta:4',16),('delta:2',48),('event',16)]:
        if (HERE/f"vectors-{m.replace(':','-')}-12-{n}.npz").exists():compare(tr,ca,ev,m,n)

