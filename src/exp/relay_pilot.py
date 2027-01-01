"""Is there any room for a message after the client's own signed history is supplied?"""
from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from exp.broad import *
from scipy.special import expit
from threadpoolctl import threadpool_limits

def local(x,names):
    select=lambda field:x[:,names.index(field)].astype('d')
    s=select('S')
    cols=[]
    for j in (1,3,12,72,288):
        y=select(f'body{j}')
        cols.extend([-np.sign(y),np.clip(-y*np.sqrt(12)/(s+.2),-4.,4.),np.log(select(f'rv{j}')+.1)])
    return np.column_stack(cols)

def extract():
    path=HERE/'local.npz'
    if path.exists():
        with np.load(path) as v:return v['x']
    p=Panel(DATA)
    with np.load(HERE/'dev.npz') as z:ix=z['idx']
    x=local(p.X[ix],p.names).reshape(-1,p.a,15)
    save(path,x=x)
    return x

def pool(h):
    cols=h.mean(1)
    cols[:,2::3]=np.median(h[:,:,2::3],axis=1)
    return cols

def encode_level(x,centers):
    return np.searchsorted((centers[:-1]+centers[1:])*.5,x)

def make_levels(x,k=8):
    bins=np.quantile(x,(np.arange(k)+.5)/k)
    for j in range(100):
        labels=encode_level(x,bins)
        cnt=np.bincount(labels,minlength=k)
        mid=np.bincount(labels,x,minlength=k)/cnt.clip(1)
        mid[cnt==0]=bins[cnt==0]
        if np.max(abs(mid-bins))<1e-7:break
        bins=mid
    return bins

def scaling(a,b,h,j):
    mu=a.mean(0);sd=a.std(0).clip(1e-5)
    x=((a-mu)/sd).clip(-3.,3.)
    y=((b-mu)/sd).clip(-3.,3.)
    level=prior_mean(x,h,24,16.)
    x-=level[h];y-=level[j]
    return x-x.mean(0),y-x.mean(0)

def components(r,sel,from_client=False):
    ids=r.fit if from_client else r.sender
    a=sel[r.mask][:,ids]
    b=sel[r.evaluation][:,r.test]
    u=sel[r.mask][:,r.sender]
    v=sel[r.evaluation][:,r.sender]
    cl=np.repeat(r.ct,a.shape[1]);ce=np.repeat(r.ce,b.shape[1])
    lx,ly=scaling(a.reshape(-1,15),b.reshape(-1,15),cl,ce)
    px,py=scaling(pool(u),pool(v),r.ct,r.ce)
    return lx.reshape(a.shape),ly.reshape(b.shape),px,py

def stats(r,title,q,base):
    err=(q-r.event)**2
    z=base-err
    gains=100*z/base.mean()
    g=gains[:,r.g]
    def decision(x):
        t=0
        for a in [.1,.2]:
            t+=(x>=a).sum()+np.sum((x<a)&r.event)/a
        return int(t)
    print(f"{title:22} {err.mean():.7f} {gains.mean():+.3f} {g.mean():+.3f} {np.sum(gains.mean(0)>0):2d} {decision(q)} "+
       f"{np.round([z.mean() for z in np.array_split(gains,6)],1)}",flush=True)

def run(r,s,data_from,prior=.33):
    a,b,x,y=components(r,s,from_client=data_from=='client')
    score=r.score-r.clock[r.ct,None]
    flat=lambda a:a.reshape(-1,a.shape[-1])
    n,m=score.shape
    base=shift(r.p,r.tev[:,None])
    p=r.p.copy()
    def show(label,q,baseline):stats(r,label,q,(baseline-r.event)**2)
    show('calendar',base,p)
    w=regress(flat(a),score.ravel(),prior*n*m)
    loc=np.einsum('ijk,k->ij',b,w)
    hist=np.einsum('ijk,k->ij',a,w)
    local0=shift(p,r.tev[:,None]+loc)
    show("signed local",local0,base)
    for how in ('ride','residual','joint'):
        if how=='joint':
            xx=np.concatenate([a,np.repeat(x[:,None,:],m,axis=1)],axis=2)
            u=regress(flat(xx),score.ravel(),prior*n*m)
            bg=b@u[:b.shape[2]]
            beta=u[b.shape[2]:]
        else:
            bg=loc
            beta=regress(x,(score if how=='ride' else score-hist).mean(1),n*prior)
        y1=y@beta
        d0=x@beta
        now=shift(p,r.tev[:,None]+bg)
        show(how+' base',now,local0)
        for z in (None,2,4,8,16):
            if z:
                centers=make_levels(d0,z)
                add=centers[encode_level(y1,centers)]
            else:add=y1
            q=shift(p,r.tev[:,None]+bg+add[:,None])
            show(how+' '+str(z),q,local0)
        print("  beta",np.round(beta,3),"std",round(y1.std(),3),flush=True)
    for tag,cols in [('sign12',[6]),('ret12',[7]),('vol12',[8]),('vol',[2,5,8,11,14]),
                     ('abs12',[6,7,8]),('sign',[0,3,6,9,12]),('signed',[j for j in range(15) if j%3!=2])]:
        dw=regress(x[:,cols],(score-hist).mean(1),prior*n)
        q=shift(p,r.tev[:,None]+loc+(y[:,cols]@dw)[:,None])
        show(tag,q,local0)

if __name__=='__main__':
    with threadpool_limits(2):
        data=prep();s=extract()
        for who in ("sender","client"):
            print(who,flush=True)
            r=Run(data,who)
            run(r,s,who)

