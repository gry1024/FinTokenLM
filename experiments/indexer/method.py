"""Numerical receiver and the independent calibration recipe."""
import os,sys
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.dont_write_bytecode=True

from query import ROOT,DB,NAMES,ORDER,PAIRS,packets
import csv, gzip, hashlib, json, math, resource, time
from pathlib import Path
import numpy as np

FIELD=next(p for p in (Path(os.getenv("QL_FIELD",ROOT)),*ROOT.parents,*(q/"field" for q in ROOT.parents))
           if (p/"language"/"weights"/"lexicon.npz").is_file())
sys.path.insert(0,str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
from engine.market import BASE,NEW,SOURCE,utc,iso
from engine.fields import series
from engine.codec import assign
from language.lexicon import Lexicon,project
from language.tape import raw_features,elementary

BOOK=hashlib.sha256((FIELD/"language"/"weights"/"lexicon.npz").read_bytes()).hexdigest()[:16]
SAMPLE=FIELD/"samples"/"december"
METHODS=("IPD","W","Wonly","shape","manual")
DAY0=utc("2026-12-01")
SIZE=np.array([1,48,16,14,16,24,32])
COLS={"IPD":[0,1,2,3,4,5],"Wonly":[0,4,6]}
TRIT=[1,3,9]
DB.mkdir(exist_ok=True)


def save(name,data):
    (DB/name).write_text(json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")


def sheet(name,rows):
    with (DB/name).open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def truth(b,u):
    q,n=b[:,5]>=u[1],b[:,4]>=u[2]
    peak=b[:,19]/b[:,4].clip(1)
    frequent=b[:,14]>=12
    return np.column_stack((q&(b[:,23]>=.60),q&(b[:,23]<=.25)&frequent,
                            n&(peak>=.60),n&(peak<=.25)&frequent,
                            q&(b[:,6]>=.50),q&(b[:,6]<=-.50)))


def trit(y):
    return y.astype("u1")@np.array([1,2,3,6,9,18],"u1")


def expand(v):
    z=(v[...,None]//np.array(TRIT,"u1"))%3
    return np.stack((z==1,z==2),axis=-1).reshape(*v.shape,6)


def baseline(b,u):
    q,n=b[:,5],b[:,4]
    flags=np.column_stack((q>=u[1],b[:,6]>=.5,b[:,6]<=-.5,b[:,7]==5,
                           (n>0)&(q*u[2]>=n*u[1])))
    return flags.astype("u1")@np.array([16,8,4,2,1],"u1")


def ipd(b,u):
    return elementary(b[:,11]/u[0],b[:,0]/u[0],b[:,4]/u[2],b[:,12]/u[0])


def auxiliary(b,u,d,key="both"):
    x,_=raw_features(b,u)
    h=((x-d["xmean"])/d["xsd"]).clip(-5,5)
    if key!="shape":
        z=(project(h,d)-d["center"])*d["factor"]
        w=assign(z,d["book"]).astype("u1")
    if key!="W":
        shape=assign(h,d["shape"]).astype("u1")
    return (w,shape) if key=="both" else w if key=="W" else shape


def archive(b,t,u,d,asset,dev):
    ideal=truth(b,u)
    w,shape=auxiliary(b,u,d)
    base=ipd(b,u)
    if dev:
        keep=(t>utc("2026-10-01"))&(t<=DAY0)
    else:
        keep=np.ones(len(t),bool)
        sym,start,count,ids=packets(SAMPLE/(asset+".qlm.gz"),BOOK)
        if (sym,start,count)!=(asset,DAY0,u[2]) or not np.array_equal(t,DAY0+300*np.arange(1,8641)):
            raise ValueError("wrong archive")
        encoded=np.array(ids,"u1")
        if not np.array_equal(encoded,np.column_stack((base,w))):
            raise ValueError("packet differs from original QLM")
        base,w=encoded[:,:3],encoded[:,3]
    h=np.column_stack((base,np.full(len(t),np.clip(int(np.floor(np.log2(u[2]))),0,15),"u1"),
                       w,shape,baseline(b,u)))
    return h[keep],ideal[keep]


def panel(assets,dev):
    d=Lexicon().d
    x,y=zip(*(archive(*series(s,"slices" if dev else "blind"),d,s,dev) for s in assets))
    return np.stack(x),np.stack(y)


def columns(x,method):
    seq=COLS.get(method,list(range(7)))
    starts=np.cumsum(np.r_[0,SIZE[seq][:-1]])
    i,p,d,mag,w,shape,hand=x.reshape(-1,x.shape[-1]).T
    absolute=np.where(p>0,np.clip(mag.astype(int)+p-7,1,23),0)
    pos=(np.zeros(len(i),"i4"),i,p,d,mag,absolute,{"manual":hand,"shape":shape}.get(method,w))
    code=np.column_stack([pos[j]+off for j,off in zip(seq,starts)]).astype("i4")
    return code,starts,int(SIZE[seq].sum())


def calibrate(x,y,method):
    from scipy.optimize import minimize
    from scipy.sparse import csr_matrix
    ind,starts,n=columns(x,method)
    # Group repeated input / observed symbol states, preserving their frequencies.
    radix=np.array([1,48,16,14,16,24,32],"i8")[COLS.get(method,list(range(7)))]
    keys=((ind-starts)*np.cumprod(np.r_[1,radix[:-1]])).sum(1)
    _,at,group,count=np.unique(keys,return_index=True,return_inverse=True,return_counts=True)
    g=ind[at]
    f=csr_matrix((np.ones(g.size),g.ravel(),np.arange(len(g)+1)*g.shape[1]),shape=(len(at),n))
    labels=y.reshape(-1,6)
    wins=np.column_stack([np.bincount(group,weights=r,minlength=len(at)) for r in labels.T])
    common=f.T@wins
    result=[]
    for off in [0,2,4]:
        target=common[:,off:off+2]
        def objective(theta):
            theta=theta.reshape(n,2)
            dot=f@theta
            val=np.exp(dot)
            den=1+val.sum(1)
            obj=(np.log(den)*count).sum()-(theta*target).sum()+4*(theta[1:]**2).sum()
            grad=f.T@(val*(count/den)[:,None])-target
            grad[1:]+=8*theta[1:]
            return obj,grad.ravel()
        sol=minimize(objective,np.zeros(n*2),method="L-BFGS-B",jac=True,
                     options=dict(maxiter=600,ftol=1.e-12,gtol=1e-7))
        if not sol.success:
            raise RuntimeError(sol.message)
        result.append(sol.x.reshape(n,2))
    weight=np.column_stack(result).round(8)
    return dict(weights=weight.tolist(),starts=starts.tolist())


def project_index(x,model,method):
    ind,_,_=columns(x,method)
    coef=np.array(model["weights"])
    z=np.zeros((len(ind),6))
    for r in ind.T:
        z+=coef[r]
    raw=np.exp(z).reshape(-1,3,2)
    return (raw/(1+raw.sum(-1,keepdims=True))).reshape(x.shape[0],-1,12,6)


def order(index,key,gap=6):
    i,j=map(ORDER.index,key)
    a,b=index[:,:,:,i],index[:,:,:,j]
    n,hrs,_=a.shape
    mass=np.zeros((n,hrs))
    empty=np.ones_like(mass)
    recent=np.zeros((gap,n,hrs))
    for x,y in zip(np.moveaxis(a,2,0),np.moveaxis(b,2,0)):
        joint=x if i==j else (0. if i//2==j//2 else x*y)
        stay=1.-x-y+joint
        survived=recent.sum(0)
        mass+=survived*y
        fresh=empty*x+survived*(x-joint)
        empty=empty*(1.-x)+recent[-1]*stay
        recent[1:]=recent[:-1]*stay
        recent[0]=fresh
    return mass


def exact(y,key,gap=6):
    i,j=map(ORDER.index,key)
    a,b=y[...,i],y[...,j]
    return np.logical_or.reduce([(a[:,:,:-k]&b[:,:,k:]).any(2) for k in range(1,gap+1)])


def rank(score):
    return np.argsort(-score,axis=1,kind="stable")
