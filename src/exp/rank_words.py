"""Development experiment: can one error word improve a pre-trained distribution?

Fit the gate separately from the readout. All methods read the same chronology.
"""
from __future__ import annotations
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import MiniBatchKMeans
from scipy.special import softmax
from engine.codec import assign,twcrps,predicted_cdf,AT,GRID
from exp.pit import prepare,indicators,cal,summarize
from exp.pit_source import HERE
from engine.market import save

S=np.array([0,.0005,.001,.002,.004,.008,.015,.02,.025,.035,.05,.07,.09,.10,.125,.15,.20,.25,.30,
            .35,.40,.45,.50,.55,.60,.65,.70,.75,.80,.85,.90,.95,.975,.99,.995,.999,1.])
F=np.array([.01,.025,.05,.10,.15,.25,.40,.5,.6,.75,.9,.975])
def split_tree(data,mode,maxleaf,seed):
    x=data['x'];y=data['y'];q=data['p']
    target=indicators(data['rank'])
    if mode=='shape':lab=((x-x.mean(0))/x.std(0).clip(.03)).clip(-3,3)
    elif mode=='plain':lab=np.column_stack([y>z for z in [.3,.4,.5,.7,.8,.9,1.,1.,1.5,2.]])
    elif mode=='event':lab=((y>1.)-q)[:,None]
    else:
        weight=float(mode.split(':')[-1]) if ':' in mode else 2.
        lab=np.column_stack([target,weight*((y>1.)-q)])
    if mode.startswith('sham'):
        lab=lab[np.random.default_rng(seed+97).permutation(len(lab))]
    model=DecisionTreeRegressor(max_leaf_nodes=maxleaf,max_features=.45,max_depth=9,
                min_samples_leaf=max(130,len(x)//170),random_state=seed).fit(x,lab)
    return model

def source(tr,ca,ev,mode,n,trees=12):
    path=HERE/f"vectors-{mode.replace(':','-')}-{trees}-{n}.npz"
    if path.exists():
        with np.load(path) as v:return v['a'],v['b'],v['u'],v['v']
    ids=[];valid=[]
    ca_z=0.;ev_z=0.
    for j in range(trees):
        seed=(4,18,26,51,975,923)[j] if j<6 else j*41+60
        mod=split_tree(tr,mode,n,seed)
        ids.append(mod.apply(ca['x']))
        valid.append(mod.apply(ev['x']))
        ca_z+=mod.predict(ca['x'])/trees
        ev_z+=mod.predict(ev['x'])/trees
    print('fitted',mode,n,flush=True)
    if ca_z.ndim==1:ca_z=ca_z[:,None];ev_z=ev_z[:,None]
    a=np.column_stack(ids);b=np.column_stack(valid)
    save(path,a=ca_z,b=ev_z,u=a,v=b)
    return ca_z,ev_z,a,b

def ranks(v):
    order=np.argsort(v,kind="stable")
    out=np.empty_like(v,dtype=float)
    out[order]=(np.arange(len(order))+.5)/len(order)
    return out

def decode(v,codes,prior=300):
    bins=np.maximum(np.searchsorted(S,v),1)
    size=max(codes)+1
    obs=np.bincount(codes*len(S)+bins,minlength=size*len(S)).reshape(-1,len(S))
    return (np.cumsum(obs,axis=1)+prior*S)/(obs.sum(1)[:,None]+prior)

def apply(q,tab,ids=None):
    i=np.searchsorted(S,q,side="right").clip(1,len(S)-1)
    w=((q-S[i-1])/(S[i]-S[i-1])).clip(0,1)
    if ids is None:ids=np.arange(len(q))
    if q.ndim>1:ids=ids[:,None]
    return tab[ids,i-1]*(1-w)+tab[ids,i]*w

def kmeans(x,b,n):
    model=MiniBatchKMeans(n,n_init=3,batch_size=2048,random_state=932,reassignment_ratio=.0001).fit(x)
    h=model.cluster_centers_
    for _ in range(3):
        c=assign(x,h)
        new=np.zeros_like(h)
        np.add.at(new,c,x)
        count=np.bincount(c,minlength=n)
        h=new[count>0]/count[count>0,None]
    return h,assign(x,h),assign(b,h)

def gain(ev,adj):
    z=ev['y']>1.
    hit=ev['core']
    a=(adj-z)**2
    b=(ev['p']-z)**2
    scores=(b-a)/b.mean()*100
    book=np.column_stack([ev['p'][hit],adj[hit]]).reshape(-1,16,2)
    top=np.argsort(-book,axis=1,kind='stable')[:,:2,:]
    hits=np.take_along_axis(z[hit].reshape(-1,16,1),top,axis=1).sum((0,1))
    return (scores.mean(),scores[hit].mean(),scores[z].sum()/len(z),scores[~z].sum()/len(z),
            int(hits[1]-hits[0]))

def screen(tr,ca,ev,mode='delta',n=16,trees=12):
    z,b,u,w=source(tr,ca,ev,mode,n,trees)
    v=ranks(ca['rank'])
    raw=ev['p']
    def emit(title,q):
        a=gain(ev,q)
        print(f"{mode:9} {n:3} {title:<11} "+" ".join(f"{f:+.3f}" for f in a),flush=True)
    soft=np.zeros((len(raw),len(S)),float)
    for j in range(trees):
        one=decode(v,u[:,j],prior=180)
        soft+=one[w[:,j]]/trees
    emit("forest",apply(raw,soft))
    if mode not in ("shape","plain","event"):
        emit("past",np.clip(raw+b[:,-1]/2,0,1))
    for k in (4,8,16,32,64):
        centers,read,word=kmeans(z,b,k)
        table=decode(v,read,prior=200)
        emit(f"word{k}",apply(raw,table,word))
        if k in (8,32):
            dist=((b[:,None,:]-centers[None,:,:])**2).sum(2)
            weights=softmax(-dist/np.median(np.partition(dist,1)[:,1]).clip(.00001)*1.25,axis=1)
            emit(f"soft{k}",apply(raw,weights@table))
    if mode.startswith('delta'):
        for k in (8,32):
            h,i,j=kmeans(z[:,-1:],b[:,-1:],k)
            emit(f"gate{k}",apply(raw,decode(v,i,prior=200),j))

if __name__=='__main__':
    tr,ca,ev=prepare()
    for tag in (sys.argv[1:] or ['delta:2,16','delta:4,16','delta:2,48','event,16','plain,16','sham,16','shape,16']):
        m,n=tag.split(',')
        screen(tr,ca,ev,m,int(n))

