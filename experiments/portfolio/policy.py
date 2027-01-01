"""Precommitted long-only sleeve decisions. Realized outcomes are never inputs."""
from core import *

def mixture(prob,params):
    """Shared conditional severity, estimated on the source markets before each fold."""
    lo=params[:,0]
    hi=params[:,1]
    m=lo[:,0,None]+prob*(hi[:,0,None]-lo[:,0,None])
    s=lo[:,1,None]+prob*(hi[:,1,None]-lo[:,1,None])
    return position(m,s)

def size_switch(coeff):
    m0,s0=coeff[0]; m1,s1=coeff[1]
    return np.clip((m0-s0)/(m0-s0+s1-m1),0.,1.)

def equal_gross(rank,symbols):
    order=np.argsort(symbols)
    highest=order[np.argsort(-rank[:,order],axis=1,kind="stable")[:,:2]]
    a=np.ones(rank.shape,float)
    np.put_along_axis(a,highest,0.,axis=1)
    return a

def plans(data):
    # Only forecast fields, known history and the public clock enter this function.
    out={}
    for key in P_NAMES:
        p=data["p_"+key].astype(float)
        for family,coeff in (("mixed","main"),("capped","cap")):
            out[family,key]=mixture(p,data["train_"+coeff][data["month"]])
        out["half",key]=np.where(p>=.20,.5,1.)
        out["same",key]=equal_gross(p,data["assets"])
        if "native_"+key in data:
            out["native",key]=data["native_"+key].astype(float)
    for key in ("prev","dual"):
        r=data[key]
        out["passive",key]=1./np.maximum(1.,r)
        out["same",key]=equal_gross(r,data["assets"])
    for name,amount in (("full",1.),("half",.5),("flat14",.875)):
        out["passive",name]=np.full(data["prev"].shape,amount)
    return out

def floor(y):
    return np.minimum(y-1.,0.)**2

def loss(a,y):
    return np.square(a*y-1.)

def risk(a,y):
    taken=a*y
    gap=taken-1.
    err=gap*gap
    excess=np.maximum(gap,0.)**2
    short=err-excess
    n=y.size
    frac=max(1,int(np.ceil(.01*n)))
    return dict(n=n,weight=a.mean(),invested=(a>0).mean(),cash=1-a.mean(),
        usage=taken.mean(),over=int((taken>1).sum()),over2=int((taken>2).sum()),
        over4=int((taken>4).sum()),over8=int((taken>8).sum()),
        p99=np.quantile(taken,.99),es99=np.partition(taken.ravel(),-frac)[-frac:].mean(),
        worst=taken.max(),track=err.mean(),rmse=np.sqrt(err.mean()),absolute=abs(gap).mean(),
        excess=excess.mean(),under=short.mean(),floor=floor(y).mean(),regret=(err-floor(y)).mean(),
        above4_contribution=err[y>4].sum()/n,above8_contribution=err[y>8].sum()/n,
        trim4=loss(a,np.minimum(y,4)).mean(),sleeve_mae=abs(taken-1).mean())
