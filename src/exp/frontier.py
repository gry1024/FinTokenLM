"""Tail guards for the rate/distortion experiment. Distinguish calibration shrinkage from codec distortion."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from exp.coding import *

def report_diff(book,cur,y,core,desc):
    ids=encode(book,cur)
    recv=decode(book,ids)
    report(recv,y,core,desc,cur)
    dist=np.sum((recv[:,:-1]-cur[:,:-1])**2*np.diff(GRID),axis=1)
    order=np.argsort(dist)[::-1]
    print('d share top 10',np.round(dist[order[:10]].sum()/dist.sum(),4),'max',np.round(dist.max(),4),'ids',np.unique(ids).size,flush=True)
    extra=twcrps(recv,y)-twcrps(cur,y)
    if desc=='origin':
        print('max contribution',np.sort(extra)[-5:],flush=True)
        j=order[:4]
        print(np.c_[j,ids[j],y[j],quantile(cur[j],.5),quantile(recv[j],.5)],flush=True)

def guard(cur,ratio=1.):
    tr=cur
    rng=np.random.default_rng(942)
    pieces=[tr]
    for f,q in zip([.33,.6,1.5,2.,3.,5.,8.,13.,21.,32.],[.009,.02,.01,.01,.009,.008,.006,.004,.003,.002]):
        take=rng.choice(len(tr),size=round(len(tr)*q*ratio),replace=False)
        exposure=GRID/f
        left=np.minimum(len(GRID)-2,np.searchsorted(GRID,exposure,side='right')-1)
        w=((exposure-GRID[left])/(GRID[left+1]-GRID[left])).clip(0,1)
        z=tr[take]
        row=z[:,left]*(1-w)+z[:,left+1]*w
        row[:,-1]=0
        pieces.append(row.astype('f'))
    return np.vstack(pieces)

def robust(tr,n,w=.2,scale=1.,scalar=False):
    ext=guard(tr,scale)
    from sklearn.cluster import MiniBatchKMeans
    ix=np.array([*IX,122,124,125,126,127,128,129,130])
    base=np.gradient(GRID[ix])
    area=(base/base.sum()*.55+.45/len(ix))*(1-w)
    area[ix==AT]+=w
    f=ext[:,ix].astype('d')*np.sqrt(area)
    # Optimize the tail-distance reference. Reuse for both scalar controls and VQ.
    if scalar:
        ix=np.array([AT])
        area=np.ones(1)
        f=ext[:,ix].astype('d')
    v=MiniBatchKMeans(n,n_init=2,batch_size=4096,random_state=712,reassignment_ratio=.0001).fit(f)
    centers=v.cluster_centers_
    for _ in range(5):
        label=assign(f,centers)
        count=np.bincount(label,minlength=n)
        for j in range(len(ix)):
            centers[:,j]=np.where(count>0,np.bincount(label,f[:,j],minlength=n)/count.clip(1),centers[:,j])
    z=np.zeros((n,tr.shape[1]),float)
    np.add.at(z,label,ext)
    z=z[count>0]/count[count>0,None]
    z=z[z[:,AT].argsort()]
    return dict(centers=z.tolist(),table=z.tolist(),columns=ix.tolist(),metric=area.tolist())

if __name__=='__main__':
    with threadpool_limits(2):
        prec,cur,fit,y,core=data(['a-stable','a-latent'])
        report_diff(fitbook(prec,256),cur,y,core,'origin')
        for v in (64,256):
            for r in (.2,1.,2.,5.):
                for w in (.04,.3):
                    b=robust(prec,v,w,r)
                    report_diff(b,cur,y,core,f"{v}-{r}-{w}")

