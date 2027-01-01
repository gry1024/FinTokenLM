"""Operational interpretation and post-hoc engineering sensitivities."""
from run import Archive,OUT,dispatch,delta_hours,HEADER,REQ,XH,dump,table,np,json


def effects(group):
    c=Archive(group)
    p,x,y=c.p["word"],c.p["raw"],c.target
    call=dispatch(c.t,c.symbols,p)
    mask=c.settled
    h=np.where(call,x,p)
    volume=(call*int(HEADER+REQ)+delta_hours(c.t,call)*XH).sum(1)
    details=json.loads((OUT/(group+"-frames.json")).read_text())
    traffic={k:v[2] for k,v in details["traffic"].items()}
    update=details["updates"]
    full_update=update["vocabulary"]+update["raw"]
    installs={}
    for key in ("x","64","32"):
        full=traffic["push_"+key]+full_update
        partial=traffic["word"]+traffic["pull_"+key]+full_update+update["word"]
        # Hypothetical fee of one currency unit per decimal GB.
        save=(full-partial)/1e9
        installs[key]=dict(full=full,selective=partial,one_per_gb=save,
                           break_even_per_1000=save*1000/call.sum())
    delay=[]
    for kbit in (1,4,8,64):
        # The full batch finishes or all fall back. Eventual delivery still
        # warms the next round, even when results are late.
        dt=60.0+8.0*volume/(1000*kbit)
        assert dt.max()<3600
        late=dt>300
        loss=(np.where(late[:,None],p,h)-y)**2
        delay.append(dict(kbps=kbit,late_hours=late.sum(),late_requests=call[late].sum(),
                 p95_s=np.quantile(dt,.95),slowest_s=dt.max(),brier=np.nanmean(loss)))
    # Same 20% utility accounting as proof/read.py. A review costs 1 and can
    # prevent 5 on a real crossing. No invented investment P&L.
    delta=(h>=.2).astype(int)-(p>=.2).astype(int)
    changes=np.where(mask,delta*(5*y-1),0.)
    count=c.cal.resample(c.settled.sum(1))
    value=c.cal.resample(changes.sum(1))/count*1000
    alert=dict(check_change=delta[mask].sum(),hit_change=delta[y==1].sum(),
               value=changes.sum(),per_1000=changes.sum()*1000/c.n,
               ci=np.quantile(value,[.025,.975]).tolist())
    # This split by realized outcome is explanatory only. Normalize by ALL
    # settled rows so the two contributions add to the reported Brier change.
    contributions=[]
    for observed in (0,1):
        sel=call&(y==observed)
        gain=np.where(sel,(p-y)**2-(x-y)**2,0.)
        sim=c.cal.resample(gain.sum(1))/count
        contributions.append(dict(event=observed,selected=sel.sum(),sum=gain.sum(),
                             difference=gain.sum()/c.n,interval=np.quantile(sim,[.025,.975]).tolist()))
    # Selection concentration, using *only* the original short p for bins.
    bins=[]
    edges=[0,.05,.20,.50,.80,1.01]
    for lo,hi in zip(edges,edges[1:]):
        sample=mask&(p>=lo)&(p<hi)
        chosen=sample&call
        bins.append(dict(group=group,lo=lo,hi=min(1.,hi),n=sample.sum(),selected=chosen.sum(),
                    p_short=p[chosen].mean(),p_x=x[chosen].mean(),rate=y[chosen].mean(),
                    total_gain=(((y-p)**2-(y-x)**2)[chosen]).sum()))
    risk=dispatch(c.t,c.symbols,p,mode="risk")
    returns=np.nansum((y-p)**2-(y-h)**2,axis=1)
    contrasts=dict(both= (call&risk).sum(),different=(call&~risk).sum(),
                   affected_hours=np.any(call!=risk,axis=1).sum(),
                   improved_hours=(returns>0).sum(),harmed_hours=(returns<0).sum())
    return dict(group=group,installs=installs,delay=delay,alert=alert,contrasts=contrasts,
           contributions=contributions,
           peak=volume.max(),bps_required=volume.max()*8/240),bins


if __name__=="__main__":
    data={}
    rows=[]
    for group in ("client","cohort","early"):
        data[group],by=effects(group)
        rows.extend(by)
    dump("effects.json",data)
    table("bands.csv",rows)
