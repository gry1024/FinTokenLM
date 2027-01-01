"""Post-hoc residual haircut and non-overlapping liquidation continuation."""
from dispatch import ARMS,ROOT,SIZE,np,names,date
from exchange import settle,tape,volume
from data import SAMPLES,periods,load
from report import save,dump
import argparse,json,resource


def breakeven(r):
    # g(h)=mean[adverse(TWAP,h)-adverse(W,h)]. Between adjacent breakpoints
    # each row is either identically zero or linear in the residual haircut h.
    ok=r["complete"]
    a=settle(r,0); b=settle(r,ARMS.index("TWAP"))
    level=grad=0.
    breaks=[0.,1.e4]
    weights=[0.,0.]
    for d,sign in ((b,1.),(a,-1.)):
        x,z=d["loss"][ok],d["mark"][ok]
        level+=sign*x.clip(min=0).sum()
        grad+=sign*z[x>=0].sum()
        select=(x<0)&(x+1.e4*z>0)
        breaks.extend(-x[select]/z[select])
        weights.extend(sign*z[select])
    order=np.argsort(breaks)
    t=np.asarray(breaks)[order]
    slope=grad+np.cumsum(np.asarray(weights)[order])
    val=level+np.r_[0.,np.cumsum(slope[:-1]*np.diff(t))]
    roots=np.flatnonzero((val[1:]*val[:-1]<=0)&(np.diff(t)>0)&(slope[:-1]!=0))
    at=[float(t[i]-val[i]/slope[i]) for i in roots]
    den=(a["mark"][ok]-b["mark"][ok]).sum()
    signed=(b["loss"][ok]-a["loss"][ok]).sum()/den if den else None
    return dict(adverse_intersections=at,signed_intersection=float(signed) if signed is not None else None,
           curve=[dict(h=h,gain=float(np.interp(h,t,val)/ok.sum())) for h in (0,2,5,10,20,50,100)])


def follow(kind,r):
    N=len(r["t"])
    open_ok=(r["t"]%7200==0)&r["complete"]
    data=np.zeros((N,3,2))
    visible=np.zeros(N,bool)
    end=np.zeros(N)
    for m in periods(kind):
        candidates=open_ok&(r["t"]>=date(m))&(r["t"]+7500<=date(m,1))
        for j,s in enumerate(names(kind)):
            ix=np.flatnonzero(candidates&(r["symbol"]==j))
            if not len(ix):
                continue
            d=tape(kind,s,m,r["t"][ix]+3600)
            scale=d.price/r["price"][ix]
            assert np.allclose(d.buffer*scale,r["end"][ix])
            limit=volume(d,.01).reshape(len(ix),-1)/scale[:,None]
            available=np.cumsum(limit,axis=1)
            p=d.close.reshape(len(ix),-1)*scale[:,None]
            for level in range(3):
                left=(1.-r["main_size"][ix,level]).clip(0,1)
                lots=np.diff(np.minimum(available,left[:,None]),axis=1,prepend=0.)
                data[ix,level,0]=lots.sum(1)
                data[ix,level,1]=(lots*p).sum(1)
            end[ix]=d.end*scale
            visible[ix]=d.available==240
        print(kind,m,"peak",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,"MiB",flush=True)
    ok=visible
    rows=[]
    for j,k in enumerate(ARMS):
        orig=settle(r,j)
        extra=data[np.arange(N),r["action"][:,j]]
        for step in (0,1):
            done=(orig["qty"]+step*extra[:,0]).clip(0,1)
            cash=orig["net"]+.9995*step*extra[:,1]
            residual=(1.-done)*(end if step else r["end"])
            loss=(1.-cash-residual)*1.e4
            avg=lambda a:float(a[ok].mean())
            rows.append(dict(arm=k,minutes=65+60*step,n=int(ok.sum()),adverse=avg(loss.clip(min=0)),
                         signed=avg(loss),net=SIZE*avg(cash),remaining=SIZE*avg(residual),
                         filled=avg(done),finished=int((done[ok]>1.-1.e-10).sum()),worst=loss[ok].max()))
    missing=sum(((r["t"]%7200==0)&(r["t"]>=date(m))&(r["t"]+7500<=date(m,1))&~ok).sum() for m in periods(kind))
    return rows,int(missing)


def run(kind,dest):
    folder=dest/kind
    r=load(kind)
    cross=breakeven(r)
    print(kind,cross,flush=True)
    carry,missing=follow(kind,r)
    print("excluded",missing)
    for x in carry:
        if x["arm"] in ("TWAP","W","IPD"):
            print(x)
    save(folder,"carry",carry)
    summary=json.loads((folder/"desk.json").read_text())
    summary["residual"]=dict(**cross,carry=carry,missing=missing)
    dump(folder,summary)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("sample",choices=SAMPLES)
    cli.add_argument("--out",type=type(ROOT),default=ROOT/"records")
    args=cli.parse_args()
    run(args.sample,args.out)
