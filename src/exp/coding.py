"""Compare probability and distribution quantizers at fixed on-wire rates."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import *
from engine.codec import *
from exp.trial import score
from threadpoolctl import threadpool_limits
F=CACHE/"fields"
RES=F/"dense_runs"

def data(tags):
    params=np.concatenate([np.load(RES/(t+'.npz'))["z"] for t in tags],axis=0)
    with np.load(F/'dense.npz') as z:
        a=z['assets']
        t=z['t']
        y=z['y'][:,:,0]
    mask=(t>=utc('2026-10-22'))&(t+3900<=utc('2026-11-05'))
    val=(t>=utc('2026-11-05'))&(t+3900<=utc('2026-12-01'))
    fit=y[mask].ravel()/GATE
    valid=y[val].ravel()/GATE
    ix=np.repeat(t[val]%3600==0,len(a))
    tr=params[:,:len(fit),:]
    z=params[:,len(fit):,:][:,ix]
    return predicted_cdf(tr),predicted_cdf(z),fit,valid[ix],np.tile(np.isin(a,BASE),ix.sum()//len(a))

def report(z,y,core,label,ref):
    d=score(z[:,AT],y>1.,63,core)
    b=twcrps(z,y,0).mean()
    t=twcrps(z,y).mean()
    dist=np.mean(np.sum(np.square(z[:,:-1]-ref[:,:-1])*np.diff(GRID),axis=1))
    print(f"{label:<20}BS {d['brier']:.6f} C {b:.6f} T {t:.6f} hits {d['t2']}/{d['t8']} p {d['avg']:.4f} cost {d['f10']}/{d['f20']} d {dist:.7f}",flush=True)

def compare(tags):
    prec,cur,fit,y,core=data(tags)
    print(tags,prec.shape,cur.shape,flush=True)
    report(cur,y,core,'continuous',cur)
    for size in [16,32,64,128,256]:
        for single in [False,True]:
            b=fitbook(prec,size,scalar=single)
            ids=encode(b,cur)
            head=f"w{size}"+("p" if single else "")
            report(decode(b,ids),y,core,head,cur)
            if not single and size>=32:
                for prior in [300.,1500.]:
                    upd=observed(b,prec,fit,prior)
                    report(decode(upd,ids),y,core,head+f'.{int(prior)}',cur)

if __name__=='__main__':
    with threadpool_limits(2):compare(sys.argv[1:] or ['a-stable','a-latent'])

