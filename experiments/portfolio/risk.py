"""Score all policies against a common ex-ante target, never against realized P&L."""
from policy import *

def count_days(n,span,reps=20000):
    rng=np.random.default_rng(991271+span)
    out=np.empty((reps,n),dtype=np.float32)
    for lo in range(0,reps,512):
        rows=out[lo:lo+512]
        rows.fill(0)
        start=rng.integers(n,size=(len(rows),(n+span-1)//span))
        daily=((start[...,None]+np.arange(span))%n).reshape(len(rows),-1)[:,:n]
        np.add.at(rows,(np.arange(len(rows))[:,None],daily),1.)
    return out

def uncertainty(pairs,data,part):
    t=data["t"]
    day=t//86400-t[0]//86400
    n=int(day.max()+1)
    count=np.bincount(day).astype(float)
    difference=np.column_stack([x.mean(1) for x,y in pairs])
    baseline=np.column_stack([y.mean(1) for x,y in pairs])
    def aggregate(a):
        return np.stack([np.bincount(day,weights=row) for row in a.T],axis=1)
    change=aggregate(difference)
    scale=aggregate(baseline)
    result=[dict() for _ in pairs]
    for q,span in enumerate((7,14) if part=="history" else (3,7)):
        w=count_days(n,span)
        denom=(w@count)[:,None]
        d=w@change
        for label,values in (("delta",d/denom),("percent",100*d/(w@scale))):
            for k,alpha in (("individual",.025),("adjusted",.025/14)):
                lo,hi=np.quantile(values,[alpha,1-alpha],axis=0)
                for j,r in enumerate(result):
                    key=("main" if q==0 else "long")+"_"+label+"_"+k
                    r[key+"_low"]=lo[j]; r[key+"_high"]=hi[j]
        del w
    return result

def assess_pair(data,pol,arm,ref,family="mixed"):
    y=data["y"]
    p=pol[family,arm];q=pol[family,ref]
    lp=loss(p,y);lq=loss(q,y);d=lq-lp
    full=d.mean()
    over_a=p*y>1; over_b=q*y>1
    high=y>4
    row=dict(family=family,candidate=arm,reference=ref,n=d.size,
        ref_track=lq.mean(),candidate_track=lp.mean(),gain=full,percent=100*full/lq.mean(),
        regret_gain_pct=100*full/(lq-floor(y)).mean(),
        position_delta=p.mean()-q.mean(),prevented=(over_b&~over_a).sum(),additional=(~over_b&over_a).sum(),
        excess_gain=(np.maximum(q*y-1,0)**2-np.maximum(p*y-1,0)**2).mean(),
        absolute_gain=(abs(q*y-1)-abs(p*y-1)).mean(),
        cap4_gain=(loss(q,y.clip(max=4))-loss(p,y.clip(max=4))).mean(),
        le4_component=d[~high].sum()/y.size,gt4_component=d[high].sum()/y.size,
        gt8_component=d[y>8].sum()/y.size,
        without_largest=(d.sum()-d.ravel()[np.argmax(y)])/(d.size-1))
    row["under_gain"]=full-row["excess_gain"]
    for name,group in (("asset",np.broadcast_to(np.arange(d.shape[1]),d.shape)),
            ("month",np.broadcast_to(data["month"][:,None],d.shape)),
            ("day",np.broadcast_to((data["t"]//86400-data["t"][0]//86400)[:,None],d.shape))):
        n=np.bincount(group.ravel())
        z=np.bincount(group.ravel(),weights=d.ravel())
        row["positive_"+name]=int((z>0).sum())
        if len(n)>1:
            loo=(d.sum()-z)/(d.size-n)
            row["loo_"+name+"_min"]=loo.min()
            row["loo_"+name+"_max"]=loo.max()
    return row,(d,lq)

def by_fold(part,data,pol):
    out=[]
    for j,m in enumerate(data["months"]):
        h=data["month"]==j
        y=data["y"][h]
        c=data["train_main"][j]
        row=dict(sample=part,period=m,n=y.size,start=stamp(data["t"][h][0]),
            last=stamp(data["t"][h][-1]),max_y=y.max(),events=(y>1).sum(),extreme=(y>4).sum(),
            train_n=data["train_n"][j],train_yes=data["train_event"][j],train_max=data["train_max"][j],
            m0=c[0,0],s0=c[0,1],m1=c[1,0],s1=c[1,1],cut=size_switch(c),
            cut_cap=size_switch(data["train_cap"][j]))
        for (family,arm),a in pol.items():
            if family not in ("mixed","native","passive"): continue
            row[family+"_"+arm]=loss(a[h],y).mean()
        out.append(row)
    return out

def tail(part,data,pol):
    y=data["y"]; ix=np.argwhere(y>4)
    rows=[]
    for i,j in ix:
        row=dict(sample=part,symbol=data["assets"][j],origin=data["t"][i],utc=stamp(data["t"][i]),
            realized=y[i,j],gate_bp=data["gate"][i,j],return_bp=data["net"][i,j],
            previous=data["prev"][i,j])
        for a in ("R","R+W","R+vol","trade","local","joint","T-W","T-IPD","T-XW","T-X"):
            row["p_"+a]=data["p_"+a][i,j]
            for k in ("mixed","native"):
                row[k+"_"+a]=pol[k,a][i,j]
        rows.append(row)
    return sorted(rows,key=lambda row:-row["realized"])

def main():
    scores=[];pairs=[];months=[];severe=[];daily=[];brier=[]
    for part in SPLITS:
        d=output(part)
        y=d["y"]; p=plans(d)
        note(part,len(p),"rules",y.shape)
        for key in P_NAMES:
            x=d["p_"+key].astype(float)
            brier.append(dict(sample=part,arm=key,prob=x.mean(),rate=(y>1).mean(),bs=np.mean((x-(y>1))**2)))
        for (f,key),a in p.items():
            scores.append(dict(sample=part,family=f,model=key,**risk(a,y)))
        main_rows=[]; arrays=[]
        for family in ("mixed","native","same","half","capped"):
            for arm,ref in PAIRS:
                row,vals=assess_pair(d,p,arm,ref,family)
                record=dict(sample=part,**row)
                if family=="mixed":
                    main_rows.append(record);arrays.append(vals)
                pairs.append(record)
        for row,ci in zip(main_rows,uncertainty(arrays,d,part)): row.update(ci)
        yday=d["t"]//86400
        for j in range(int(yday.min()),int(yday.max())+1):
            m=yday==j
            item=dict(sample=part,day=stamp(j*86400)[:10],n=y[m].size)
            for key in dict.fromkeys(k for pair in PAIRS for k in pair):
                item[key]=loss(p["mixed",key][m],y[m]).sum()
            daily.append(item)
        months.extend(by_fold(part,d,p));severe.extend(tail(part,d,p))
        del p,d,arrays
        note(part,"complete")
    for k,x in (("risk",scores),("effects",pairs),("folds",months),("extremes",severe),
                ("risk_daily",daily),("probability",brier)):
        write_rows(k,x)
if __name__=="__main__":
    main()
