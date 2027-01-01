"""Where did the risk budget go? Decompose the primary loss into three exact terms."""
from policy import *
from inputs import interval,producers,GATE
from context.learn import development

def concentration(period,expected):
    # Only the already matured sender observations used in the lookup table.
    start,end=interval(period,-2),interval(period,0)
    table=np.zeros(((end-start)//86400,6))
    extreme=None
    for asset in producers(period):
        b,t,u=development(period,asset)
        i=np.flatnonzero((t>=start)&(t+3900<=end))
        # Round through the same single-precision state as context.readout.
        v=(b[:,11]/u[0]).astype("f").astype(float)
        y=np.linalg.norm(v[i[:,None]+np.arange(2,14)],axis=1).astype("f").astype(float)/GATE
        day=((t[i]-start)//86400).astype(int)
        event=y>1
        for j,z in enumerate((~event,(~event)*y,(~event)*y*y,event,event*y,event*y*y)):
            table[:,j]+=np.bincount(day,weights=z.astype(float),minlength=len(table))
        k=int(np.argmax(y))
        if extreme is None or y[k]>extreme[0]:
            extreme=y[k],asset,stamp(t[i[k]])
    def coeff(totals):
        a,b,c,d,e,f=totals
        return np.array([[b/a,c/a],[e/d,f/d]])
    total=table.sum(0)
    heavy=int(np.argmax(table[:,5]))
    c=coeff(total)
    alt=coeff(total-table[heavy])
    assert np.allclose(c,expected,rtol=1e-6,atol=1e-8)
    return dict(period=period,peak_day=stamp(start+heavy*86400)[:10],largest_market=extreme[1],
        largest_origin=extreme[2],largest=extreme[0],incidents=int(total[3]),
        share_of_event_count=table[heavy,3]/total[3],share_of_event_second=table[heavy,5]/total[5],
        originally_starts=size_switch(c),omitted_starts=size_switch(alt),
        originally_min=c[1,0]/c[1,1],omitted_min=alt[1,0]/alt[1,1],
        original_second=c[1,1],omitted_second=alt[1,1])

def rows(part,d,p):
    x=d["y"]
    n=x.size
    periods=np.broadcast_to(d["month"][:,None],x.shape)
    prior=d["train_main"][d["month"]]
    lower=prior[:,1,0,None]/prior[:,1,1,None]
    unavoidable=floor(x)
    forced=(lower*x-1).clip(min=0)**2
    hmax=int(np.argmax(x.max(1)))
    critical=d["t"]//86400==d["t"][hmax]//86400
    is_peak=np.arange(len(x))==hmax
    out=[]
    for arm in P_NAMES:
        a=p["mixed",arm]
        prob=d["p_"+arm]
        y=a*x
        err=(y-1)**2
        over=(y-1).clip(min=0)**2
        avoidable=err-unavoidable-forced
        assert np.min(avoidable)>-1e-9
        for tag,mask in (("all",np.ones(x.shape,bool)),("extreme",x>4),
                ("peak",np.broadcast_to(is_peak[:,None],x.shape)),
                ("peakday",np.broadcast_to(critical[:,None],x.shape))):
            m=np.asarray(mask,bool)
            if not m.any(): continue
            out.append(dict(sample=part,arm=arm,where=tag,n=m.sum(),observed=(m&(x>1)).sum(),
                over=(m&(y>1)).sum(),unavoidable_over=(m&(lower*x>1)).sum(),
                no_warning=(m&(x>1)&(prob<.2)).sum(),miss_to_loss=(m&(y>1)&(prob<.2)).sum(),
                track_contribution=err[m].sum()/n,
                floor_contribution=unavoidable[m].sum()/n,
                forced_contribution=forced[m].sum()/n,
                residual_contribution=avoidable[m].sum()/n,
                excess_contribution=over[m].sum()/n,
                no_warning_excess=over[m&(prob<.2)].sum()/n,
                warning_excess=over[m&(prob>=.2)].sum()/n,
                share_all_error=err[m].sum()/err.sum(),
                share_all_excess=over[m].sum()/over.sum()))
    return out

def differences(part,d,p):
    y=d["y"]
    index=np.argmax(y.max(1)); t=d["t"]
    day=t//86400
    shortly=day[index]
    result=[]
    for arm,ref in PAIRS:
        a,b=p["mixed",arm],p["mixed",ref]
        delta=loss(b,y)-loss(a,y)
        press=np.maximum(b*y-1.,0.)**2-np.maximum(a*y-1.,0.)**2
        for state,z in (("more_risk",a>b+1.e-8),("less_risk",a<b-1.e-8),("same",abs(a-b)<=1.e-8),
            ("maximum_hour",np.broadcast_to((np.arange(len(y))==index)[:,None],y.shape)),
            ("maximum_day",np.broadcast_to((day==shortly)[:,None],y.shape)),
            ("outside_maximum_day",np.broadcast_to((day!=shortly)[:,None],y.shape))):
            if z.any():
                result.append(dict(sample=part,candidate=arm,reference=ref,group=state,n=z.sum(),
                    higher_under=(z&(a*y<1)&(a<b)).sum(),
                    fewer_over=(z&(b*y>1)&(a*y<=1)).sum(),more_over=(z&(a*y>1)&(b*y<=1)).sum(),
                    delta_mean=np.mean(delta[z]),attribution=delta[z].sum()/y.size,
                    excess=press[z].sum()/y.size,under=(delta[z]-press[z]).sum()/y.size))
    return result

def case_rows(part,d,pol):
    y=d["y"]; i,j=np.unravel_index(np.argmax(y),y.shape)
    data=[];path=[]
    t=int(d["t"][i])
    prior=d["train_main"][d["month"][i]]
    hs=d["net"][i]
    for k,asset in enumerate(d["assets"]):
        row=dict(sample=part,utc=stamp(t),market=asset,peak=int(k==j),
                gate=d["gate"][i,k],rv=y[i,k]*d["gate"][i,k],ratio=y[i,k],previous=d["prev"][i,k],
                net_return=np.expm1(hs[k]/1.e4),p_min=prior[1,0]/prior[1,1],
                slot_volume=d["amount"][i,k,1])
        for arm in ("R","R+W","R+vol","trade","local","joint","T-W","T-IPD","T-X","T-XW"):
            row["prob_"+arm]=d["p_"+arm][i,k]
            row["mix_"+arm]=pol["mixed",arm][i,k]
            row["native_"+arm]=pol["native",arm][i,k]
        row["prev"]=pol["passive","prev"][i,k]
        data.append(row)
    for slot in range(13):
        close=t+300*(slot+1)
        b=d["ret"][i,j,slot]
        path.append(dict(sample=part,market=d["assets"][j],utc=stamp(close),buffer=int(slot==0),
            ret_bp=b,rv_bp=d["rv"][i,j,slot],notional=d["amount"][i,j,slot],
            range_bp=d["width"][i,j,slot],cum_logret_bp=d["ret"][i,j,1:slot+1].sum(),
            cum_rv_bp=np.linalg.norm(d["rv"][i,j,1:slot+1])))
    return data,path

def main():
    totals=[];results=[];priors=[];cases=[];paths=[]
    for part in SPLITS:
        d=output(part)
        pol=plans(d)
        totals.extend(rows(part,d,pol))
        results.extend(differences(part,d,pol))
        c,x=case_rows(part,d,pol)
        cases.extend(c);paths.extend(x)
        for j,period in enumerate(SPLITS[part]):
            priors.append(concentration(period,d["train_main"][j]))
            note(period)
        del d,pol
    for k,rows_ in dict(bounds=totals,sources=results,tail_training=priors,peak=cases,peak_path=paths).items():
        write_rows(k,rows_)
if __name__=="__main__":
    main()
