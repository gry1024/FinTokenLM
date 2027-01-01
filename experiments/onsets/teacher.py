"""Score one-step hazards and the direct-hour head. These are not AR trajectories."""
from core import *
from metrics import summary,intervals,decision,avg,rate

def per_market(sym):
    t,a,c,u=dev(sym)
    q=287+np.arange(NQ)
    amp=a[:,0].astype(float)/GATE
    last=amp[q[:,None]+np.arange(-11,1)]
    future=amp[q[:,None]+np.arange(2,14)]
    prev=c[q[:,None]+np.arange(-12,0),0]
    out=dict(t=t[q],now=np.linalg.norm(last,axis=1),y=np.linalg.norm(future,axis=1),
         last=amp[q],next=amp[q+1],previous_i=prev.max(1),current_i=c[q,0],
         next_i=c[q+1,0],market=np.full(len(q),SOURCE.index(sym),np.int16))
    for k in (32,36):
        last_i=np.maximum.accumulate(np.where(c[:,0]>=k,np.arange(len(c)),-1000))
        out[f"age{k}"]=np.minimum(99,q-last_i[q]).astype("u1")
    with np.load(SCRATCH/f"teacher_{sym}.npz") as f:
        for arm in ARMS:
            # Positions 0..11 each hour. Position 12 is a duplicated whole-hour query.
            data=f[arm][:,:,:12,:].mean(0,dtype=float).reshape(N*12,-1)[:NQ]
            for j,key in enumerate(f["columns"]):
                out[arm+"_"+key]=data[:,j]
    return out

def combine(syms):
    result={}
    for j,sym in enumerate(syms):
        fields=per_market(sym)
        if not result:
            result={k:np.empty(len(v)*len(syms),dtype=v.dtype) for k,v in fields.items()}
        for k,v in fields.items():
            result[k][j*len(v):(j+1)*len(v)]=v
    return result

def groups(x,k):
    age=x[f"age{k}"]
    eligible=age>=12
    first=(x["current_i"]>=k)&(x["previous_i"]<k)
    return dict(all=np.ones(len(age),bool),eligible=eligible,
        eligible_below=eligible&(x["now"]<=1),eligible_above=eligible&(x["now"]>1),
        recent=~eligible,first=first,repeated=(age==0)&~first,
        since5_15=(age>0)&(age<=3),since20_30=(age>=4)&(age<=6),since35_55=(age>=7)&(age<=11))

def logscore(p,y):
    p=p.clip(1.e-12,1.-1.e-12)
    return -np.where(y,np.log(p),np.log1p(-p))

def compare(x):
    rows=[];diff=[]; refresh=[]
    days=x["t"]//86400-DAY0
    # Truth at the issue time and past age define cohorts. No next symbol enters selection.
    for k in (32,36):
        for name,m in groups(x,k).items():
            if not m.any(): continue
            active=np.flatnonzero(m)
            for outcome,truth in ((f"i{k}",x["next_i"]>=k),("hour",x["y"]>1),("double",x["y"]>2)):
                label=truth[m]
                for a in ARMS:
                    p=x[a+"_"+outcome][m]
                    d=summary(p,label)
                    d.update(nll=avg(logscore(p,label)),events_expected=float(p.sum()))
                    if outcome.startswith("i"):
                        d["observed_i_nll"]=avg(-np.log(x[a+"_truth"][m].clip(1.e-12)))
                    rows.append(dict(reference_i=k,known=name,target=outcome,model=a,**d))
                    if outcome=="hour":
                        # Do not compare different targets. Simulate holding a prior recommendation.
                        for lag in (1,12):
                            ix=active[x["t"][active]>=START+lag*300]
                            old=x[a+"_hour"][ix-lag]
                            new=x[a+"_hour"][ix]
                            z=truth[ix]
                            stale=summary(old,z)
                            changed=summary(new,z)
                            refresh.append(dict(reference_i=k,known=name,lag_min=lag*5,model=a,n=len(ix),
                                prevalence=avg(z),old=avg(old),new=avg(new),old_brier=stale["brier"],
                                new_brier=changed["brier"],old_cost=stale["cost"],new_cost=changed["cost"],
                                old_flags=stale["alerts"],new_flags=changed["alerts"],old_tp=stale["tp"],
                                new_tp=changed["tp"],old_fp=stale["fp"],new_fp=changed["fp"]))
                b=x["base_"+outcome];w=x["word_"+outcome]
                gain=(b-truth)**2-(w-truth)**2
                if name in ("all","eligible","eligible_below","first","recent"):
                    diff.append(dict(reference_i=k,known=name,target=outcome,n=m.sum(),
                        **intervals(days,gain,m,days=DAYS)))
    write_csv("five_minute_scores",rows)
    write_csv("five_minute_contrast",diff)
    write_csv("five_minute_refresh",refresh)

def align(x):
    # A descriptive chart conditional on realized first entries. Never estimate skill on this chart.
    rows=[];cases=[]
    for k in (32,36):
        candidates=np.flatnonzero(groups(x,k)["first"])
        valid=(x["t"][candidates]>=START+3600)&(x["t"][candidates]<=END-3900-3600)
        events=candidates[valid]
        low=x["now"][events-1]<=1
        for i in events:
            sym=SOURCE[x["market"][i]]
            case=dict(reference_i=k,symbol=sym,close=int(x["t"][i]),utc=iso(x["t"][i]),
                prior=x["now"][i-1],peak_i=x["current_i"][i],size=x["last"][i],next_i=x["next_i"][i],
                prior_target=x["y"][i-2],after_target=x["y"][i])
            for a in ARMS:
                for label,j in (("minus60",-12),("minus10",-2),("minus5",-1),("now",0),("plus5",1),("plus60",12)):
                    case[f"{a}_hour_{label}"]=x[a+"_hour"][i+j]
                    case[f"{a}_hazard_{label}"]=x[f"{a}_i{k}"][i+j]
            cases.append(case)
        for typ,ii in (("all",events),("cold",events[low]),("warm",events[~low])):
            if not len(ii): continue
            for lag in range(-12,13):
                q=ii+lag
                row=dict(reference_i=k,pre=typ,offset_min=lag*5,n=len(q),
                   markets=len(np.unique(x["market"][ii])),known_hour=avg(x["now"][q]),
                   actual_hour=avg(x["y"][q]>1),actual_next=avg(x["next_i"][q]>=k))
                for arm in ARMS:
                    hour=x[arm+"_hour"][q]
                    hazard=x[f"{arm}_i{k}"][q]
                    row[arm+"_hour"]=avg(hour)
                    row[arm+"_hazard"]=avg(hazard)
                    row[arm+"_hour_flags"]=int((hour>=.1).sum())
                    row[arm+"_hazard_flags"]=int((hazard>=.1).sum())
                    row[arm+"_hazard_median"]=float(np.median(hazard))
                rows.append(row)
    write_csv("onset_trace",rows)
    write_csv("onsets",cases)

def main():
    x=combine(SOURCE)
    note("query count",len(x["t"]))
    compare(x)
    align(x)
    note("teacher readout complete")
if __name__=="__main__":
    main()
