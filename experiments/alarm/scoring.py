"""Operating metrics for a repetition-aware alert desk on a synchronized panel."""
import numpy as np
from desk import (MODELS, PAIRS, RULES, HOUR, ground_truth, summary, dispatch, windows)


def schema(time,assets,y,p,rv,gate=1.,ranks=None):
    """Convenience adapter. Pass fractional probabilities, y=RV/gate and 13 raw blocks.

    The core dispatch API supports other input streams; this batch adapter uses
    the fixed model names in desk.PAIRS to preserve the designated contrasts.
    """
    t = np.asarray(time,dtype=np.int64)
    y=np.asarray(y,float)
    data=dict(t=t,assets=np.asarray(assets),p=p,y=y,ranks=ranks or {})
    w=windows(t,rv,gate)
    assert np.allclose(w["cumulative"][:,:,-1],y,atol=2e-5)
    c=ground_truth(t,y,w["calm"],w["lead"],w["build"])
    valid=c.available[1:,0]
    assert np.allclose(w["follow"][1:,:,0][valid],y[:-1][valid],atol=2e-5)
    data.update(**w,chain=c)
    return data


def from_rows(d):
    return schema(d["t"],d["assets"],d["y"],{k:d["p_"+k] for k in MODELS},d["rv"],d["gate"],
                  ranks={k:d[k] for k in ("prev","dual")})


def history(data):
    c=data["chain"];t=data["t"]
    n=int(c.available[:,0].sum())
    return dict(hours=n,markets=int(c.available.sum()),candidate=int(c.calm.sum()),
        crosses=int(c.event.sum()),new=int(c.onset.sum()),clean=int(c.clean.sum()),
        other=int((c.onset & ~c.clean).sum()),
        continued=int((c.event & ~c.onset).sum()),left=int((c.event & (c.root<0)).sum()),
        clean_over2=int((c.clean & (c.y>2)).sum()),
        clean_median=float(np.median(c.lead[c.clean])),
        clean_after20=int((c.clean & (c.lead>=20)).sum()),
        full_ceiling=int(c.clean.any(axis=1).sum()),
        light=int((c.calm.sum(axis=1)==0).sum()),start=int(t[0]),end=int(t[-1]))


def policies(data):
    c=data["chain"]
    main={};rows=[];hits={}
    count=c.available[:,0].sum()
    for name,rule in RULES.items():
        arms=dict(data["p"])
        if rule.fixed is not None:
            arms.update(data["ranks"])
        for key,prob in arms.items():
            d=dispatch(data["t"],data["assets"],prob,c.calm,rule)
            row=summary(c,d)
            for field in ("checks","clean","gain10"):
                row[field+"_per24"]=24*row[field]/count
            rows.append(dict(policy=name,model=key,**row))
            if name=="desk":
                main[key]=d
            hits[(name,key)] = (row["checks"],row["clean"])
    return rows,main,hits


def split(data):
    c=data["chain"]
    masks=dict(calm_first=c.clean,other_first=c.onset&~c.clean,
        continuation=c.event&~c.onset,no_event=c.available&~c.event,
        calm=c.calm,not_calm=c.available&~c.calm,all=c.available)
    losses={k:(np.asarray(x,float)-c.event)**2 for k,x in data["p"].items()}
    observations=[]
    for key,score in losses.items():
        prob=data["p"][key]
        for tag,mask in masks.items():
            observations.append(dict(model=key,part=tag,n=int(mask.sum()),
                events=int(c.event[mask].sum()),issued10=int((mask&(prob>=.1)).sum()),
                mean_p=prob[mask].mean(),brier=score[mask].mean(),
                contribution=score[mask].sum()/c.available.sum()))
    differences=[]
    for arm,ref in PAIRS:
        a=data["p"][arm]>=.1
        b=data["p"][ref]>=.1
        regions=dict(masks,both_low=c.calm&~a&~b,both_high=c.calm&a&b,
                     arm_only=c.calm&a&~b,ref_only=c.calm&~a&b)
        delta=losses[ref]-losses[arm]
        for tag,mask in regions.items():
            differences.append(dict(candidate=arm,reference=ref,part=tag,n=int(mask.sum()),
                clean=int((mask&c.clean).sum()),delta=delta[mask].sum()/c.available.sum(),
                percent=100*delta[mask].sum()/losses[ref][c.available].sum()))
    return observations,differences


def draws(count, span, n=20000):
    rng=np.random.default_rng(76331+span)
    days=len(count)
    ans=np.zeros((n,days),np.float32)
    for i in range(0,n,512):
        block=ans[i:i+512]
        roots=rng.integers(days,size=(len(block),(days+span-1)//span))
        path=((roots[...,None]+np.arange(span))%days).reshape(len(block),-1)[:,:days]
        np.add.at(block,(np.arange(len(block))[:,None],path),1)
    return ans


def compare(data,main,span):
    c=data["chain"]
    t=data["t"]
    date=t//86400
    mark=(date-date.min()).astype(int)
    daily=lambda z:np.bincount(mark,weights=z,minlength=int(mark.max())+1)
    count=daily(c.available[:,0].astype(float))
    rows=[];monthly=[]
    agg=dict(hours=count,clean=daily(c.clean.sum(1)),events=daily(c.event.sum(1)))
    for key,d in main.items():
        agg[key+"_n"]=daily(d.called.sum(1))
        agg[key+"_h"]=daily((d.called&c.clean).sum(1))
    day_rows=[dict(day=str(np.datetime64(int(date.min()+i),"D")),
                   **{k:int(row[i]) for k,row in agg.items()}) for i in range(len(count))]
    months=np.array([row["day"][:7] for row in day_rows])
    weeks=(date.min()+np.arange(len(months))+3)//7
    diff=[]
    for candidate,ref in PAIRS:
        x=main[candidate].called;y=main[ref].called
        hit=x&c.clean;other=y&c.clean
        h=agg[candidate+"_h"]-agg[ref+"_h"]
        k=agg[candidate+"_n"]-agg[ref+"_n"]
        a=int(h.sum());b=int(k.sum())
        net=10*h-k
        diff.append(net)
        item=dict(candidate=candidate,reference=ref,checks=b,hits=a,
            extra=int((hit&~other).sum()),missed=int((other&~hit).sum()),
            shared=int((hit&other).sum()),neither=int((c.clean&~hit&~other).sum()),
            value=10*a-b,per24=24*net.sum()/count.sum(),
            value5=5*a-b,value20=20*a-b,delta20min=int((hit&(c.lead>=20)).sum())-int((other&(c.lead>=20)).sum()))
        for label,code in (("months",months),("weeks",weeks)):
            vals=[];loo=[]
            for period in np.unique(code):
                mask=code==period
                val=net[mask].sum()
                vals.append(val)
                if label=="months":
                    monthly.append(dict(candidate=candidate,reference=ref,month=period,
                        hours=int(count[mask].sum()),hits=int(h[mask].sum()),checks=int(k[mask].sum()),
                        net=int(val),net_per24=24*val/count[mask].sum()))
                if count[~mask].sum()>0:
                    loo.append(24*net[~mask].sum()/count[~mask].sum())
            item[label]=len(vals)
            item[label+"_positive"]=int((np.asarray(vals)>0).sum())
            item[label+"_negative"]=int((np.asarray(vals)<0).sum())
            item[label+"_omit_low"]=min(loo) if loo else None
            item[label+"_omit_high"]=max(loo) if loo else None
        rows.append(item)
    weights=draws(count,span)
    paths=24*(weights@np.stack(diff,axis=1))/(weights@count[:,None])
    for key,alpha in (("ci",.025),("joint",.025/16)):
        low,high=np.quantile(paths,[alpha,1-alpha],axis=0)
        for j,row in enumerate(rows):
            row[key+"_low"]=low[j]
            row[key+"_high"]=high[j]
    return rows,day_rows,monthly
