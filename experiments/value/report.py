"""Ticket-weighted outcomes, matched by issue; synchronized calendar-day bootstrap."""
from dispatch import ARMS,LEVELS,np
from exchange import SCHEDULES,SIZE,settle
import csv,json
from pathlib import Path


def save(folder,file,rows):
    with (folder/(file+".csv")).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def means(r,j,mode,d,ok,keys):
    avg=lambda x:float(np.mean(x[ok]))
    x=d["loss"]
    bad=x.clip(min=0)
    # Keep same-hour baskets together. Weight each basket by its active order count.
    together=np.bincount(keys[ok],weights=x[ok])
    tail=max(1,int(np.ceil(ok.sum()/100)))
    row=dict(arm=ARMS[j],mode=mode,n=int(ok.sum()),adverse=avg(bad),signed=avg(x),
          sd=float(x[ok].std()),worst=float(x[ok].max()),es99=float(np.partition(x[ok],-tail)[-tail:].mean()),
          basket=float(together.clip(min=0).sum()/ok.sum()),filled=avg(d["qty"]),finished=int(d["done"][ok].sum()),
          minutes=avg(d["age"]),turnover=avg(d["gross"]),fee=SIZE*avg(d["fee"]),
          net=SIZE*avg(d["net"]),residual=SIZE*avg(d["mark"]))
    if mode=="main":
        b=r["buffer"]
        row.update(delay=1.e4*avg(1.-b),execution=1.e4*avg(d["qty"]*b-d["gross"]),
                   opportunity=1.e4*avg((1.-d["qty"])*(b-r["end"])),cost=1.e4*avg(d["fee"]))
    return row


def bootstrap(w,ref,n,days):
    # Draw synchronous whole days. No reordering within teams or assets.
    length=len(n)
    rng=np.random.default_rng(748024+days)
    delta=ref-w
    draw=[]
    a=np.column_stack((delta,n))
    count=(length+days-1)//days
    for _ in range(100):
        ix=rng.integers(length,size=(200,count))
        take=((ix[:,:,None]+np.arange(days))%length).reshape(200,-1)[:,:length]
        num,den=a[take].sum(1).T
        draw.extend(num/den)
    q=np.quantile(draw,[.025/6,.025,.975,1-.025/6])
    return dict(zip(("low6","low","high","high6"),q.tolist()))


def summarize(r,folder):
    seen=r["complete"]
    day=r["t"]//86400
    first=day.min(); days=day-first
    slots=(r["t"]-r["t"][0])//3600*2+r["team"]
    daytot=lambda x:np.bincount(days,weights=x*seen)
    n=daytot(np.ones_like(day)).astype(int)
    records=[]; profiles={}; stress=[]; stats={}; adverse={}; amounts={}
    daily=[dict(date=str(np.datetime64(int(first+i),"D")),n=int(count)) for i,count in enumerate(n)]
    for j,k in enumerate(ARMS):
        for mode in SCHEDULES:
            ok=np.ones_like(seen) if mode.startswith("pending_") else seen
            d=settle(r,j,mode)
            row=means(r,j,mode,d,ok,slots)
            if mode!="main":
                stress.append(row)
                continue
            loss=d["loss"].clip(min=0)
            adverse[k]=loss
            amounts[k]=d["qty"]
            totals=daytot(loss)
            stats[k]=totals
            for a,b in zip(daily,totals):
                a[k]=b
            records.append(row)
            for code in (0,2):
                chosen=(r["action"][:,j]==code)&seen
                if not chosen.any():
                    continue
                v=r["rv"][chosen]
                profiles[k,code]=dict(arm=k,speed=LEVELS[code],n=len(v),mean_bp=v.mean(),
                    mean_variance=(v**2).mean(),adverse=loss[chosen].mean(),filled=d["qty"][chosen].mean())
    # Expected cost of uniformly permuting the fixed number of fast/slow tickets.
    count=np.bincount(slots)[slots]
    w=(count//2)/count
    combo=np.column_stack((w,1.-2*w,w))
    liquid=r["main_size"].clip(0,1)
    gap=1.e4*(1.-r["main_cash"]*.9995-(1.-liquid)*r["end"][:,None])
    random_loss=(combo*gap.clip(min=0)).sum(1)
    stats["random"]=daytot(random_loss)
    for a,b in zip(daily,stats["random"]):
        a["random"]=b
    extra=dict(adverse=random_loss[seen].mean(),filled=(combo*liquid).sum(1)[seen].mean())
    comps=[]
    for j,k in enumerate(ARMS[1:],1):
        diff=stats[k]-stats["W"]
        changed=(r["action"][:,0]!=r["action"][:,j])&seen
        drop=np.argmax(stats["W"])
        row=dict(ref=k,gain_bp=diff.sum()/n.sum(),gain_pct=100*diff.sum()/stats[k].sum(),
                 change=int(changed.sum()),added=int((adverse["W"][changed]<adverse[k][changed]).sum()),
                 lost=int((adverse["W"][changed]>adverse[k][changed]).sum()),
                 fill_delta=(amounts["W"][seen]-amounts[k][seen]).mean(),
                 omit_day=daily[drop]["date"],omit_gain=(diff.sum()-diff[drop])/(n.sum()-n[drop]))
        if k in ("IPD","TWAP"):
            for span in (28,7):
                for label,v in bootstrap(stats["W"],stats[k],n,span).items():
                    row[f"d{span}_{label}"]=v
        comps.append(row)
    for name,table in (("execution",records),("comparison",comps),("stress",stress),
                       ("daily",daily),("sorting",list(profiles.values()))):
        save(folder,name,table)
    return dict(orders=int(n.sum()),pending=int((~seen).sum()),teams=int(r["team"].max()+1),
                models=records,comparisons=comps,random=extra,loss=adverse["W"],ref=adverse["IPD"])


def dump(folder,doc):
    def roundoff(o):
        if isinstance(o,dict):
            return {k:roundoff(v) for k,v in o.items()}
        if isinstance(o,(tuple,list)):
            return [roundoff(v) for v in o]
        if isinstance(o,np.integer):
            return int(o)
        if isinstance(o,(float,np.floating)):
            return round(float(o),7)
        return o
    (folder/"desk.json").write_text(json.dumps(roundoff(doc),ensure_ascii=False,allow_nan=False,
                              separators=(",",":"))+"\n")
