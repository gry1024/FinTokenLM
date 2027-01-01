"""Replicate selective queries from the published proof package, using NumPy only."""
from __future__ import annotations
import sys,os,json,csv,argparse
from datetime import datetime,timezone
sys.dont_write_bytecode=True
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from panel import Archive,HERE
from policy import dispatch,wire,delta_hours,REQ,HEADER,SHORT,XH
import numpy as np
OUT=HERE/"records"


def compare(c,loss,ref):
    """Loss difference is ref minus candidate. Preserve synchronous weekly blocks."""
    result=c.cal.paired(loss[c.ix],ref[c.ix])
    block=result["blocks"]["168"]
    return dict(difference=result["absolute"],interval=block["absolute"],
                gain_pct=result["percent"],gain_interval=block["percent"],
                months=sum(g>0 for g in result["monthly"]),wins=result["wins"])


def gap(c,diff,if_zero,if_one):
    """Simultaneous differences for settled rows and strict bounds on open rows."""
    gain=np.nansum(diff)
    welfare=c.cal.resample(np.nansum(diff,axis=1))
    n=c.cal.resample(c.settled.sum(1))
    ends=np.stack([if_zero[c.pending],if_one[c.pending]])
    limits=[(gain+f(ends,axis=0).sum())/c.active.sum() for f in (np.min,np.max)]
    return dict(difference=gain/c.n,interval=np.quantile(welfare/n,[.025,.975]).tolist(),
                worst_best_open=limits)


def expected_loss(y,p,x,mask):
    # Linear in assignment probability. Never score the mean of the two forecasts here.
    return (1-mask)*(y-p)**2+mask*(y-x)**2


def operations(c,p,x,mask):
    f=p>=.2
    g=x>=.2
    v=c.settled
    y=c.target==1
    up=mask*(~f&g&v)
    down=mask*(f&~g&v)
    return dict(new_true=up[y].sum(),new_false=up[~y].sum(),
                lost_true=down[y].sum(),removed_false=down[~y].sum())


def row(c,arm,mode,denom,mask,report,full):
    p,x,y=c.p[arm],c.p["raw"],c.target
    base=(y-p)**2
    cost=expected_loss(y,p,x,mask)
    mix=expected_loss(y,p,(x+p)/2,mask)
    b,h,z=map(np.nanmean,(base,cost,(y-x)**2))
    n=c.n
    return dict(group=c.group,arm=arm,rule=mode,divisor=denom,
            count=report["calls"],pending=round(float(mask[c.pending].sum()),4),
            initial=b,brier=h,all_x=z,half_weight=np.nanmean(mix),
            gain_pct=100*(1-h/b),recovered_pct=100*(b-h)/(b-z),
            request_pct=100*report["calls"]/full["calls"],
            bytes=round(report["x_bytes"]),no_reuse=round(report["x_no_reuse"]),
            traffic_pct=100*report["x_bytes"]/full["x_bytes"],
            with_short_pct=100*(report["x_bytes"]+full["short14" if arm=="base" else "short19"])/full["x_bytes"],
            **operations(c,p,x,mask))


def decompose(c,other,mask_a,mask_w):
    """Two reorderings: hold probability source or hold the selected list fixed."""
    p_a,p_w,x,y=c.p[other],c.p["word"],c.p["raw"],c.target
    aa=expected_loss(y,p_a,x,mask_a)
    wa=expected_loss(y,p_w,x,mask_a)
    aw=expected_loss(y,p_a,x,mask_w)
    ww=expected_loss(y,p_w,x,mask_w)
    # Paired gains in absolute Brier units; relative denominator differs for each fixed route.
    delta_route=.5*(aa-aw+wa-ww)
    delta_read=.5*(aa-wa+aw-ww)
    return dict(replaced=int(np.sum(mask_a&~mask_w)),total=compare(c,ww,aa),
                hold_word=compare(c,ww,wa),hold_other=compare(c,aw,aa),
                route=compare(c,aa-delta_route,aa),
                readout=compare(c,aa-delta_read,aa))


def main_table(c,schedules,full):
    m=schedules["word","uncertain"]
    q=schedules["word","random"]
    p,x,y=c.p["word"],c.p["raw"],c.target
    b=(y-p)**2
    h=expected_loss(y,p,x,m)
    z=(y-x)**2
    r=expected_loss(y,p,x,q)
    flow=wire(c.t,m)
    def gain(coef):
        return gap(c,*[coef*((outcome-p)**2-(outcome-x)**2) for outcome in (y,0,1)])
    checks={"all_vs_none":gain(1),"above_half":gain(m.astype(float)-.5),
            "vs_uniform":gain(m-q)}
    aux={}
    for mode in ("risk","disagree","cache"):
        aux[mode]=compare(c,h,expected_loss(y,p,x,schedules["word",mode]))
    short=full["short19"]
    hslot=delta_hours(c.t,m)[m]
    # An extra 64-byte envelope packs every available per-market FP32 into one frame.
    fixed=dict(vector32=len(c.t)*HEADER+full["calls"]*4,
               x_over_full_pct=100*flow["x_bytes"]/full["x_bytes"],
               plus_short_pct=100*(short+flow["x_bytes"])/full["x_bytes"],
               reload_unchanged_pct=100*flow["x_no_reuse"]/full["x_bytes"],
               immediate=int((hslot==1).sum()),cold=int((hslot==24).sum()),
               mean_hours=hslot.mean())
    by_m=[]
    for month in np.unique(c.cal.month):
        ix=c.cal.month==month
        by_m.append(dict(group=c.group,month=str(month),calls=int(m[ix].sum()),
                     scheduled=int(c.active[ix].sum()),settled=int(c.settled[ix].sum()),
                     before=np.nanmean(b[ix]),after=np.nanmean(h[ix]),
                     uniform=np.nanmean(r[ix]),all_x=np.nanmean(z[ix]),
                     bytes=int(wire(c.t[ix],m[ix])["x_bytes"])))
    select=m&c.settled
    # What changes on a query? Separate mechanically different opinions
    # from the direction that the actual outcome rewards.
    d=x[select]-p[select]
    raw_gain=np.nansum(b-h)
    residual=y[select]-p[select]
    why=dict(alignment=float(2*np.dot(d,residual)),change_cost=float(d@d),net=raw_gain,
             improve=int((h[select]<b[select]).sum()),harm=int((h[select]>b[select]).sum()),
             tied=int((h[select]==b[select]).sum()),queried=int(select.sum()),
             alert=operations(c,p,x,m))
    arm_info={k:decompose(c,k,schedules[k,"uncertain"],m) for k in SHORT if k!="word"}
    passed=all(v["interval"][0]>0 and v["worst_best_open"][0]>0 for v in checks.values()) and fixed["x_over_full_pct"]<100
    return dict(n=c.n,active=int(c.active.sum()),t=len(c.t),assets=c.symbols,
        pending=int(c.pending.sum()),picks_pending=int(m[c.pending].sum()),passed=passed,
        before=np.nanmean(b),after=np.nanmean(h),uniform=np.nanmean(r),all_x=np.nanmean(z),
        recovered=raw_gain/np.nansum(b-z),checks=checks,
        vs_none=compare(c,h,b),vs_all=compare(c,h,z),vs_uniform=compare(c,h,r),
        same_budget=aux,attribution=arm_info,mechanism=why,
        full=full,queried=flow,accounting=fixed),by_m


def examples(c,m):
    """First changed 20% decisions, correct and incorrect, with full decision rosters."""
    p,x=c.p["word"],c.p["raw"]
    flips=m&c.settled&((p>=.20)!=(x>=.20))
    age=delta_hours(c.t,m)
    cases=[]
    for good in (True,False):
        eligible=flips&(((x>=.2)==(c.target==1))==good)
        hours=np.where(eligible.any(axis=1))[0]
        if not len(hours):
            continue
        i=hours[0]
        symbol=lambda j:c.symbols[j]
        first=min(np.where(eligible[i])[0],key=symbol)
        ranking=sorted(np.where(c.active[i])[0],key=lambda j:(-p[i,j]*(1-p[i,j]),symbol(j)))
        rows=[]
        for rank,j in enumerate(ranking,start=1):
            picked=bool(m[i,j])
            rows.append(dict(rank=rank,asset=int(j),symbol=symbol(j),p=float(p[i,j]),
                   uncertainty=float(p[i,j]*(1-p[i,j])),chosen=picked,
                   bytes=int(REQ+HEADER+XH*age[i,j]) if picked else 0,
                   x_after=float(x[i,j]) if picked else None,
                   truth_after=float(c.rv[i,j]) if c.settled[i,j] else None))
        cases.append(dict(group=c.group,changed_to_correct=good,
                 t=int(c.t[i]),origin_utc=datetime.fromtimestamp(c.t[i],timezone.utc).isoformat(),
                 example=symbol(first),selected=int(m[i].sum()),board=rows))
    return cases


def dump(name,obj):
    def number(x):
        return x.item()
    (OUT/name).write_text(json.dumps(obj,default=number,allow_nan=False,indent=2)+"\n")


def table(name,rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(group):
    c=Archive(group)
    full=wire(c.t,c.active,push=True)
    views=[]
    for denom in (8,4):
        sched={}
        for a in SHORT:
            modes=("uncertain","risk","cache","random")+(("disagree",) if a!="base" else ())
            for mode in modes:
                mask=dispatch(c.t,c.symbols,c.p[a],denom,mode,c.p["base"])
                sched[a,mode]=mask
                charge=wire(c.t,mask)
                views.append(row(c,a,mode,denom,mask,charge,full))
        if denom==8:
            summary,monthly=main_table(c,sched,full)
            cases=examples(c,sched["word","uncertain"])
    dump(group+".json",summary)
    dump(group+"-cases.json",cases)
    table(group+".csv",views)
    table(group+"-months.csv",monthly)
    print(group,"passed",summary["passed"],"recovered",round(100*summary["recovered"],2),
          "traffic",round(summary["accounting"]["x_over_full_pct"],2),
          "gain CI",summary["vs_none"]["gain_interval"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("group",nargs="+",choices=["client","cohort","early"])
    for group in parser.parse_args().group:
        run(group)
