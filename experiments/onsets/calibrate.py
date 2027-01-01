"""Secondary analysis. Can cheap past-only scale recalibration substitute for W?

The pseudo-count is one per forecast rank. Equal weights on day 1. At 00:00 UTC
only outcomes already settled (t+65 min <= 00:00) may update either cohort.
"""
from core import *
from metrics import intervals,scores,summary,draw_day_counts
from hourly import pool_arm
from report import read

def weighted_crps(s,y,w):
    # Sorted s. The pairwise half-distance is sum w_j*s_j*(F_j+F_{j-1}-1).
    return (abs(s-y[:,None])-s*(2*np.cumsum(w)-w-1))@w

def evaluate(arm,x):
    f,_=pool_arm(arm,x)
    del _
    width=f.shape[1]
    n=len(f)
    day=(x["t"]-START)//86400
    high=x["now"]>1
    s=x["y"]
    fields=("raw","pit","log","scale","praw","ppit","rank","low","one","two","four","eight")
    z={k:np.empty(n,float) for k in fields}
    for d in range(30):
        present=day==d
        previous=x["t"]+3900<=START+d*86400
        for state in [False,True]:
            ok=high==state
            past=previous&ok
            counts=np.bincount(z["rank"][past].astype(int),minlength=width).astype(float)
            w=(counts+1)/(counts.sum()+width)
            ids=np.flatnonzero(present&ok)
            for j in range(0,len(ids),192):
                ix=ids[j:j+192]
                p=np.sort(f[ix].astype(float),axis=1)
                y=s[ix]
                centered=(p<y[:,None]).sum(1)+.5*(p==y[:,None]).sum(1)
                z["rank"][ix]=np.floor(width*(centered+.5)/(width+1))
                z["raw"][ix]=scores(p,y)
                z["pit"][ix]=weighted_crps(p,y,w)
                z["log"][ix]=scores(np.log1p(p),np.log1p(y))
                z["scale"][ix]=z["raw"][ix]/np.maximum(1,x["now"][ix])
                z["praw"][ix]=(p>1).mean(1)
                z["ppit"][ix]=(p>1)@w
                for k,lo,hi in (("low",0.,1.),("one",1.,2.),("two",2.,4.),("four",4.,8.),("eight",8.,np.inf)):
                    z[k][ix]=scores(p.clip(lo,hi),y.clip(lo,hi))
    np.savez_compressed(SCRATCH/f"pit_{arm}.npz",**z)
    return z

def relative_contrast(day,above,a,b,span):
    weights=draw_day_counts(30,span,5000)
    def group(mask):
        numer=np.bincount(day[mask],weights=(a-b)[mask],minlength=30)
        denom=np.bincount(day[mask],weights=a[mask],minlength=30)
        return 100*numer.sum()/denom.sum(),100*(weights@numer)/(weights@denom)
    h,ds=group(above)
    l,dl=group(~above)
    row=dict(above_pct=h,below_pct=l,difference_pp=h-l)
    for key,v in (("above",ds),("below",dl),("difference",ds-dl)):
        row[f"{key}_lo{span}"],row[f"{key}_hi{span}"]=np.quantile(v,[.025,.975])
    return row

def main():
    x=read("hourly")
    day=(x["t"]-START)//86400; above=x["now"]>1
    wide={"all":np.ones(len(day),bool),"above":above,"below":~above}
    data={}
    for arm in ARMS:
        data[arm]=evaluate(arm,x)
        note(arm,"calibrated")
    base,word=[data[k] for k in ARMS]
    rows=[]; contrasts=[]; caps=[]; assets=[]
    for kind in ("raw","pit","scale","log","low","one","two","four","eight","praw","ppit"):
        a,b=base[kind],word[kind]
        if kind in ("praw","ppit"):
            a=(a-(x["y"]>1))**2;b=(b-(x["y"]>1))**2
        both=dict(measure=kind)
        for span in (3,7):
            both.update(relative_contrast(day,above,a,b,span))
        contrasts.append(both)
        for name,keep in wide.items():
            d=a-b
            sy=x["symbol"][keep]
            sums=np.bincount(sy,weights=d[keep],minlength=len(SOURCE))
            denom=np.bincount(sy,minlength=len(SOURCE))
            share=(sums.sum()-sums)/(denom.sum()-denom)
            rows.append(dict(known=name,measure=kind,n=keep.sum(),
                base=a[keep].mean(),word=b[keep].mean(),
                markets_positive=(sums>0).sum(),covered=(denom>0).sum(),asset_loo_min=share.min(),
                asset_loo_max=share.max(),exclude_kava=share[SOURCE.index("KAVA")],
                **intervals(day,d,keep)))
            if kind=="raw":
                for j,sym in enumerate(SOURCE):
                    ok=keep&(x["symbol"]==j)
                    if ok.any():
                        assets.append(dict(known=name,market=sym,n=ok.sum(),base=a[ok].mean(),
                            word=b[ok].mean(),delta=d[ok].mean(),contribution=d[ok].sum()/keep.sum()))
    for arm,z in data.items():
        for known,m in wide.items():
            for k,q in (("raw","praw"),("pit","ppit")):
                caps.append(dict(model=arm,known=known,readout=k,crps=z[k][m].mean(),
                         **summary(z[q][m],x["y"][m]>1)))
    write_csv("calibration",caps)
    write_csv("stability",rows)
    write_csv("interaction",contrasts)
    write_csv("assets",assets)
    note("done")
if __name__=="__main__":
    main()
