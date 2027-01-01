"""Predictive quantization. A reader sees the dictionary and the word ID only.

Curves are parametrized by the ratio of future realized volatility to the
asset's published gate. All group comparisons receive the same gate.
"""
from __future__ import annotations
import numpy as np
from .market import GATE
from .law import infer,curve,survival

# A discrete law with support on GRID. The j-th column is P(Y > GRID[j]).
GRID=np.r_[np.arange(0,201,2)/100.,np.arange(210,401,10)/100.,4.25,4.5,5.,6.,7.,8.,10.,12.,16.,24.,32.]
AT=int(np.searchsorted(GRID,1.))
IX=np.array([9,13,17,21,25,29,33,37,40,42,44,46,48,50,52,55,58,62,66,72,80,90,100,105,110,120])
def weights(main=.30):
    x=GRID[IX]
    area=np.gradient(x)
    area[x>=1]*=2
    area/=area.sum()
    area=area*(1.-main)
    area[IX==AT]+=main
    return area

def forecast(ensemble,x,names):
    return np.stack([infer(net,x,names) for net in ensemble])

def predicted_cdf(z,grid=GRID):
    # Use the same finite support for all comparisons, including unquantized.
    thresh=np.log(GATE*grid.clip(1e-6))
    out=np.zeros((z.shape[1],len(grid)),np.float32)
    for net in z:
        for lo in range(0,len(net),8192):
            out[lo:lo+8192]+=curve(net[lo:lo+8192],thresh)/len(z)
    if grid[-1]==GRID[-1]:out[:,-1]=0
    return out.clip(0,1)

def assign(x,centers):
    c=np.asarray(centers,dtype='d')
    c2=(c*c).sum(1)
    batches=[]
    for lo in range(0,len(x),4096):
        f=np.asarray(x[lo:lo+4096],dtype='d')
        batches.append((c2-2*(f@c.T)).argmin(1))
    return np.concatenate(batches)

def encode(book,law):
    centers=np.asarray(book['centers'])
    scale=np.sqrt(np.asarray(book['metric']))
    idx=np.asarray(book['columns'],dtype=int)
    return assign(law[:,idx]*scale,centers[:,idx]*scale)

def decode(book,ids):
    return np.asarray(book["table"],dtype='d')[np.asarray(ids,int)]

def quantile(rows,p):
    # The lower inverse CDF, including point masses at the cap.
    return GRID[(rows>1-p).sum(-1)]

def twcrps(rows,y,start=1.):
    # Integrated squared survival error. No cap on the realized target.
    i=np.searchsorted(GRID,start)
    if GRID[i]!=start:raise ValueError("choose a grid boundary")
    v=np.maximum(np.asarray(y,float)-start,0.)
    length=np.diff(GRID[i:])
    prob=rows[:,i:-1].astype('d')
    crossed=np.clip(y[:,None]-GRID[None,i:-1],0.,length)
    return v+np.sum(length*prob**2-2*prob*crossed,axis=1)

def fitbook(law,size,seed=712,main=.30,steps=5,scalar=False):
    from sklearn.cluster import MiniBatchKMeans
    cols=np.asarray([AT]) if scalar else IX
    w=np.ones(1) if scalar else weights(main)
    x=law[:,cols].astype('d')*np.sqrt(w)
    codebook=MiniBatchKMeans(size,random_state=seed,n_init=3,batch_size=3072,
                             reassignment_ratio=.001,max_iter=100).fit(x)
    centers=codebook.cluster_centers_
    for _ in range(steps):
        codes=assign(x,centers)
        count=np.bincount(codes,minlength=size)
        for d in range(x.shape[1]):
            total=np.bincount(codes,weights=x[:,d],minlength=size)
            centers[:,d]=np.where(count==0,centers[:,d],total/count.clip(1))
    mat=np.zeros((size,law.shape[1]),dtype='d')
    np.add.at(mat,codes,law)
    mat/=count.clip(1)[:,None]
    nonzero=np.where(count>0)[0]
    order=nonzero[mat[nonzero,AT].argsort()]
    book=dict(columns=cols.tolist(),metric=w.tolist(),centers=mat[order].tolist(),table=mat[order].tolist(),count=count[order].tolist())
    return book

def observed(book,law,y,prior=400.):
    idx=encode(book,law)
    cent=np.asarray(book['centers'])
    n=np.bincount(idx,minlength=len(cent))
    impulses=np.zeros_like(cent)
    j=np.searchsorted(GRID,y,side="left").clip(max=len(GRID)-1)
    np.add.at(impulses,(idx,j),1)
    freq=n[:,None]-np.cumsum(impulses,axis=1)
    tab=(prior*cent+freq)/(prior+n[:,None])
    return {**book,'table':tab.tolist(),'count':n.tolist()}

def predict(book,ensemble,x,names):
    z=forecast(ensemble,x,names)
    cont=predicted_cdf(z)
    ids=encode(book,cont)
    return ids,decode(book,ids),cont

