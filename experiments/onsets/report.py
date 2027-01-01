"""Summarize hourly signals and attribute loss, including all non-events."""
from core import *
from metrics import summary,decision,intervals,cohorts,cells,avg,rate
import gzip

def read(file):
    with np.load(SCRATCH/(file+".npz")) as d:
        return dict(d)

def load():
    x=read("hourly")
    arms={a:read(a) for a in ARMS}
    return x,arms

def cohorts_known(x):
    old,x0=x["previous"],x["now"]
    out=cohorts(old,x0)
    out["fresh_concentrated"]=out["fresh"]&(x["previous_share"]>=.5)
    out["fresh_dispersed"]=out["fresh"]&(x["previous_share"]<.5)
    out["fresh_big"]=out["fresh"]&(x0>2)
    out["high_known"]=x0>2
    return out

def strata(x):
    y=x["y"]
    return dict(all=np.ones(len(y),bool),under=y<=1,one_to_two=(y>1)&(y<=2),
        two_to_four=(y>2)&(y<=4),four_to_eight=(y>4)&(y<=8),eight_plus=y>8,
        highest=(x["ids"]==47).any(1),**cells(x["now"],y,x["share"]))

def paired(x,arms):
    day=(x["t"]-START)//86400
    nonk=x["symbol"]!=SOURCE.index("KAVA")
    rows=[]
    for name,keep in cohorts_known(x).items():
        if not keep.any(): continue
        b,w=arms["base"],arms["word"]
        arrays=dict(crps=b["crps"]-w["crps"],brier=b["bs1"]-w["bs1"],
          cost=decision(b["p1"],x["y"]>1)["cost"]-decision(w["p1"],x["y"]>1)["cost"],
          twice_brier=b["bs2"]-w["bs2"],four_brier=b["bs4"]-w["bs4"])
        for metric,delta in arrays.items():
            row=dict(known=name,metric=metric,n=keep.sum(),exclude_KAVA=avg(delta[nonk&keep]))
            row.update(intervals(day,delta,keep))
            if metric in ("crps","brier","cost"):
                losses=[]
                for a in (b,w):
                    if metric=="crps":
                        losses.append(np.array([a[f"s{seed}_crps"] for seed in SEEDS]))
                    elif metric=="brier":
                        losses.append(np.array([(a[f"s{seed}_p"]-(x["y"]>1))**2 for seed in SEEDS]))
                    else:
                        losses.append(np.array([decision(a[f"s{seed}_p"],x["y"]>1)["cost"] for seed in SEEDS]))
                for seed,d in zip(SEEDS,losses[0]-losses[1]):
                    row[f"seed_{seed}"]=avg(d[keep])
            rows.append(row)
    write_csv("contrast",rows)

def summarize_forecasts(x,arms):
    rows=[]
    for cutoff in (1,2,4,8):
        label=x["y"]>cutoff
        for name,mask in cohorts_known(x).items():
            if not mask.any(): continue
            for arm,out in arms.items():
                q=out["q90"]
                row=dict(known=name,threshold=cutoff,model=arm,
                         observed_over_p90=avg((x["y"]>q)[mask]),crps=avg(out["crps"][mask]))
                row.update(summary(out[f"p{cutoff}"][mask],label[mask]))
                rows.append(row)
    write_csv("forecasts",rows)

def refresh(x,arms):
    target=x["y"]>1
    day=(x["t"]-START)//86400
    rows=[]
    for name,m in cohorts_known(x).items():
        keep=m&(x["t"]>x["t"][0])
        for arm,r in arms.items():
            p=r["p1"]
            stale=np.roll(p,1)
            before=summary(stale[keep],target[keep])
            after=summary(p[keep],target[keep])
            v=dict(known=name,model=arm)
            for k in ("n","hits","prevalence"): v[k]=after[k]
            for k in ("predicted","alerts","tp","fp","fn","brier","cost"):
                v[f"old_{k}"]=before[k]
                v[f"new_{k}"]=after[k]
            v["old_crps"]=avg(r["old_crps"][keep])
            v["new_crps"]=avg(r["crps"][keep])
            v["started"]=int((keep&(stale<.1)&(p>=.1)).sum())
            v["stopped"]=int((keep&(stale>=.1)&(p<.1)).sum())
            gain=(stale-target)**2-(p-target)**2
            v.update(intervals(day,gain,keep))
            rows.append(v)
    write_csv("refresh",rows)

def contributions(x,arms):
    rows=[]; total=len(x["y"])
    for group,mask in strata(x).items():
        if not mask.any(): continue
        for a,r in arms.items():
            row=dict(stratum=group,model=a,n=mask.sum(),
                     under_p90=int((mask&(r["q90"]<x["y"])).sum()))
            for field in ("crps","state","decode","cross","bs1","bs_state1","bs_decode1",
                          "bs_cross1","bs2","bs_state2","bs_decode2","bs_cross2"):
                row[field]=float(r[field][mask].sum()/total)
            row["share_crps"]=float(r["crps"][mask].sum()/r["crps"].sum())
            row["share_brier"]=float(r["bs1"][mask].sum()/r["bs1"].sum())
            rows.append(row)
    write_csv("loss_account",rows)

def intensity(x,arms):
    g=arms["base"]
    y=x["y"]
    table=Lexicon().d["amp"]/GATE
    rows=[]
    for group,m in strata(x).items():
        if not m.any(): continue
        lo,hi=g["minimum"],g["maximum"]
        row=dict(stratum=group,n=m.sum(),actual_mean=avg(y[m]),
                 oracle_median_bias=avg((g["oracle_mid"]-y)[m]),
                 oracle_median_abs=avg(abs(g["oracle_mid"]-y)[m]),
                 oracle_relative_median=float(np.median(abs((g["oracle_mid"][m]-y[m])/y[m].clip(1.e-12)))),
                 oracle_max_below=int(((y>hi)&m).sum()),oracle_min_above=int(((y<lo)&m).sum()),
                 oracle_q90_below=int(((y>g["oracle_hi"])&m).sum()),
                 oracle_q10_above=int(((y<g["oracle_lo"])&m).sum()),
                 top_slots=int((x["ids"][m]==47).sum()),top_hours=int((x["ids"][m]==47).any(1).sum()),
                 above_top_slots=int((x["future"][m]>table.max()).sum()),
                 above_global_max=int((y[m]>np.sqrt(12)*table.max()).sum()))
        for cutoff in (1,2,4,8):
            event=(y>cutoff)
            row[f"uncertain_{cutoff}"]=int(((lo<=cutoff)&(hi>cutoff)&m).sum())
            row[f"unreachable_hit_{cutoff}"]=int(((hi<=cutoff)&event&m).sum())
            row[f"unreachable_calm_{cutoff}"]=int(((lo>cutoff)&~event&m).sum())
            row[f"wrong_center_{cutoff}"]=int((((g["oracle_rms"]>cutoff)!=event)&m).sum())
        rows.append(row)
    write_csv("intensity",rows)
    counts=[]
    for i in range(48):
        mask=x["ids"]==i
        values=x["future"][mask]
        if not len(values): continue
        counts.append(dict(I=i,n=len(values),markets=len(np.unique(x["symbol"][mask.any(1)])),
            hours=mask.any(1).sum(),days=len(np.unique((x["t"][mask.any(1)]-START)//86400)),
            table_min=table[i,0],table_max=table[i,-1],real_min=values.min(),real_max=values.max(),
            lower=int((values<table[i,0]).sum()),higher=int((values>table[i,-1]).sum()),
            variance_share=float((values**2).sum()/(y**2).sum())))
    write_csv("bins",counts)

def step(x,arms):
    past=x["now"]
    observed=x["future"]
    rows=[]
    for name,m in (("all",np.ones(len(past),bool)),("below",past<=1),("above",past>1)):
        for arm,out in arms.items():
            q=out["step_q90"][m]
            y=observed[m]
            for threshold in (8.,16.):
                hit=y*GATE>threshold
                flag=q*GATE>threshold
                for j in range(13):
                    ix=(slice(None),slice(None) if j==0 else j-1)
                    u=hit[ix];v=flag[ix]
                    rows.append(dict(known=name,model=arm,threshold_u=int(threshold),slot=j,
                        n=u.size,hits=u.sum(),flags=v.sum(),tp=(u&v).sum(),fp=(~u&v).sum(),
                        exceed_q90=(y[ix]>q[ix]).mean()))
    write_csv("steps",rows)

def dump(x,arms):
    cols={k:v for k,v in x.items() if v.ndim==1}
    cols["symbol"]=np.array(SOURCE)[x["symbol"]]
    cols["future_ids"]=[".".join(str(j) for j in r) for r in x["ids"]]
    for k in ("oracle_rms","minimum","maximum","oracle_mid","oracle_hi","g1","g2","g4","g8","decode"):
        cols[k]=arms["base"][k]
    for arm in ARMS:
        z=arms[arm]
        for k in ("p1","p2","p4","p8","q90","crps","state","cross"):
            cols[f"{arm}_{k}"]=z[k]
    with gzip.open(OUT/"origins.csv.gz","wt",encoding="utf8",newline="") as out:
        writer=csv.writer(out);writer.writerow(cols)
        for row in zip(*cols.values()):
            writer.writerow([format(x,".9g") if isinstance(x,(float,np.floating)) else x for x in row])

if __name__=="__main__":
    x,arms=load()
    summarize_forecasts(x,arms)
    contributions(x,arms)
    intensity(x,arms)
    refresh(x,arms)
    step(x,arms)
    paired(x,arms)
    dump(x,arms)
    note("hourly summary complete")
