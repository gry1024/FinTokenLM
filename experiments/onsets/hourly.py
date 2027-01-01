"""Trade-derived hourly targets and oracle decomposition of archived AR distributions.

Analysis only. Uses November development-market origins, historical context and
the frozen September intensity codebook. The model is never conditioned here.
"""
from core import *
from metrics import account, crossed, scores

def windows(tape,indices):
    return tape[indices[:,None]+np.arange(-11,1)]

def rms(x):
    return np.sqrt((x*x).sum(1))

def concentration(x):
    return (x*x).max(1)/(x*x).sum(1).clip(1.e-15)

def market_rows(sym,j):
    t,a,c,u=dev(sym)
    ix=np.searchsorted(t,T)
    # A row closing exactly at the issue time is observable. Index+1 is a buffer.
    amp=a[:,0].astype(float)/GATE
    last=windows(amp,ix)
    future=windows(amp,ix+13)
    old=windows(amp,ix-12)
    ids=windows(c[:,0],ix+13)
    jump=windows(a[:,5].astype(float)/GATE,ix+13)
    future_rv=rms(future)
    return dict(symbol=np.full(len(ix),j,int),t=T.copy(),unit=np.full(len(ix),u,float),
        previous=rms(old),now=rms(last),previous_share=concentration(last),
        largest_known=last.max(1),future=future,ids=ids,y=future_rv,
        share=concentration(future),largest=future.max(1),
        jump_share=(jump.max(1)/future_rv.clip(1.e-15))**2)

def assemble():
    rows=[market_rows(sym,j) for j,sym in enumerate(SOURCE)]
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}

def pool_arm(arm,x):
    # Loading one compressed NPZ member at a time avoids keeping all six archives.
    m=len(x["y"])
    pooled=np.empty((m,128*len(SEEDS)),dtype=np.float32)
    q=[]
    for j,seed in enumerate(SEEDS):
        file=PATH/"generated"/f"{arm}-{seed}-nov-3600-128.npz"
        with np.load(file) as d:
            assert np.array_equal(d["t"],x["t"]) and list(d["sym"])==list(SOURCE)
            assert np.allclose(d["y"][:,0]/GATE,x["y"],rtol=1e-5,atol=1e-5)
            pooled[:,j*128:(j+1)*128]=d["samples"][:,:,0]/GATE
            q.append(d["step_q"][:,1:,2]/GATE)
    return pooled,np.median(np.stack(q),axis=0)

def one_batch(f,z,y,codes,tab,rng,mt=1024):
    # A common reference draw is used in both arms. A vector of 12 bin IDs can
    # only be observed after settlement. No derived value goes into the forecast.
    m=len(y)
    squared=tab**2
    g=np.zeros((m,mt))
    for k in range(12):
        ix=rng.integers(0,64,size=(m,mt),dtype=np.uint8)
        g+=squared[codes[:,k,None],ix]
    np.sqrt(g,out=g)
    low,mid,high=np.quantile(g,[.1,.5,.9],axis=1)
    piece=dict(oracle_lo=low,oracle_mid=mid,oracle_hi=high,
          minimum=rms(tab[codes,0]),maximum=rms(tab[codes,-1]),
          oracle_rms=np.sqrt(squared.mean(1)[codes].sum(1)),
          median=np.quantile(f,.5,axis=1),q90=np.quantile(f,.9,axis=1),
          q99=np.quantile(f,.99,axis=1),old_crps=scores(z,y))
    for name,v in zip(("crps","state","decode","cross"),account(f,g,y)):
        piece[name]=v
    for i,threshold in enumerate((1,2,4,8)):
        p=(f>threshold).mean(1)
        a=(g>threshold).mean(1)
        label=(y>threshold).astype(float)
        piece[f"p{threshold}"]=p
        piece[f"g{threshold}"]=a
        for name,v in zip(("bs","bs_state","bs_decode","bs_cross"),crossed(p,a,label)):
            piece[f"{name}{threshold}"]=v
    for i,seed in enumerate(SEEDS):
        s=f[:,i*128:(i+1)*128]
        piece[f"s{seed}_p"]=(s>1).mean(1)
        piece[f"s{seed}_crps"]=scores(s,y)
    return piece

def evaluate(arm,x,mt):
    f,q=pool_arm(arm,x)
    lex=Lexicon()
    tab=lex.d["amp"].astype(float)/GATE
    rng=np.random.default_rng(53177)
    rows=[]
    for j in range(0,len(f),192):
        sl=slice(j,j+192)
        old=np.maximum(0,np.arange(j,min(j+192,len(f)))-1)
        rows.append(one_batch(f[sl].astype(float),f[old].astype(float),
            x["y"][sl],x["ids"][sl],tab,rng,mt))
    results={k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    # All previous-signal comparisons explicitly exclude the first origin per symbol.
    results["old_crps"][x["t"]==x["t"][0]]=np.nan
    results["step_q90"]=q
    return results

def main():
    x=assemble()
    note("observations",len(x["t"]))
    np.savez_compressed(SCRATCH/"hourly.npz",**x)
    for arm in ARMS:
        y=evaluate(arm,x,1024)
        np.savez_compressed(SCRATCH/(arm+".npz"),**y)
        note(arm)
if __name__=="__main__":
    main()
