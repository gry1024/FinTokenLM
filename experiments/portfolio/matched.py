"""Match gross risk allocation exactly at every issue time, then equal-split it."""
from execute import *

def read_all(part,scenario):
    with np.load(CACHE_LOCAL/f"{part}_{scenario}_ledger.npz") as z:
        return {k:z[k] for k in ("t","names","nav","turn","exec_track","paid","filled")}

def compare(part,d):
    p=plans(d)
    labels=[("mixed",name) for name in P_NAMES]
    cube=np.stack([p[k] for k in labels],axis=1)
    same=np.broadcast_to(cube.mean(2,keepdims=True),cube.shape)
    y=d["y"]
    original=read_all(part,"delayed")
    book(part,d,same,labels,"gross",lag=1)
    uniform=read_all(part,"gross")
    indices={tuple(k):i for i,k in enumerate(original["names"])}
    rows=[]
    for j,(_,arm) in enumerate(labels):
        z=indices["mixed",arm]
        record=dict(sample=part,model=arm,position=cube[:,j].mean())
        for key,a,r,k in (("active",cube[:,j],original,z),("uniform",same[:,j],uniform,j)):
            record[key+"_track"]=loss(a,y).mean()
            record[key+"_exec_track"]=r["exec_track"][:,k].mean()
            record[key+"_net"]=r["nav"][-1,k]/START_CASH-1
            record[key+"_turnover"]=r["turn"][:,k].sum()
            record[key+"_fee"]=r["paid"][:,k].sum()
            record[key+"_filled"]=r["filled"][:,k].mean()
            for b in (0,5):
                record[key+f"_mark{b}"]=mark_only(d["t"],a,d["net"],b)["growth"]
        record["allocation_gain"]=record["uniform_track"]-record["active_track"]
        record["return_gap"]=record["active_net"]-record["uniform_net"]
        rows.append(record)
    group={r["model"]:r for r in rows}
    delta=[]
    for arm,ref in PAIRS:
        a=group[arm]; b=group[ref]
        diff=b["active_track"]-a["active_track"]
        timing=b["uniform_track"]-a["uniform_track"]
        delta.append(dict(sample=part,candidate=arm,reference=ref,gain=diff,market_timing=timing,
                          allocation=diff-timing,active_net_gap=a["active_net"]-b["active_net"],
                          uniform_net_gap=a["uniform_net"]-b["uniform_net"]))
    return rows,delta

def daily(part):
    obs=read_all(part,"delayed")
    dates=obs["t"]//86400
    rows=[]
    for j,(family,key) in enumerate(obs["names"]):
        if family not in ("mixed","passive","native"): continue
        for day in np.unique(dates):
            t=dates==day
            rows.append(dict(sample=part,family=family,model=key,day=stamp(day*86400)[:10],
                hours=t.sum(),nav=obs["nav"][t,j][-1],low=obs["nav"][t,j].min(),high=obs["nav"][t,j].max(),
                turnover=obs["turn"][t,j].sum(),paid=obs["paid"][t,j].sum(),position_sum=obs["filled"][t,j].sum(),
                risk_sum=obs["exec_track"][t,j].sum()))
    return rows

if __name__=="__main__":
    rows=[]; diffs=[]; series=[]
    for part in SPLITS:
        a,b=compare(part,output(part))
        rows.extend(a);diffs.extend(b)
        series.extend(daily(part))
        note(part)
    write_rows("gross",rows)
    write_rows("gross_difference",diffs)
    write_rows("account_daily",series)
