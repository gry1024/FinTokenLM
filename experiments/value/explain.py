"""Post-hoc only. Attribute the realized decision without changing any schedule."""
from dispatch import ARMS,LEVELS,SIZE,ROOT,names,np
from exchange import tape,settle
from data import load,SAMPLES
from report import save
import json,argparse
from pathlib import Path


def attribution(r,roster):
    a,b=settle(r,0),settle(r,1)
    obs=r["complete"]
    team=(r["t"]-r["t"][0])//3600*2+r["team"]
    # Use contiguous slice boundaries after sorting by team and time, without future flags.
    order=np.argsort(team,kind="stable")
    sizes=np.bincount(team)
    start=np.cumsum(sizes)-sizes
    n=sizes[team]
    p=np.arange(16)
    valid=p<n[:,None]
    peers=order[np.minimum(start[team,None]+p,len(team)-1)]
    alphabet=np.argsort(np.argsort(np.array(roster)))
    who=alphabet[r["symbol"]]
    eligible=valid&(peers!=np.arange(len(team))[:,None])
    before=who[peers]<who[:,None]
    def hybrid(self_col,other_col):
        own=r["scores"][:,self_col,None]
        x=r["scores"][:,other_col][peers]
        rank=(( (x>own)|((x==own)&before) )&eligible).sum(1)
        return np.where(rank<n//2,2,np.where(rank>=(n+1)//2,0,1))
    assert np.array_equal(hybrid(0,0),r["action"][:,0])
    assert np.array_equal(hybrid(1,1),r["action"][:,1])
    gap=np.maximum(0,1-r["main_cash"]*.9995-(1-r["main_size"])*r["end"][:,None])*1e4
    lookup=lambda i,j:gap[np.arange(len(n)),hybrid(i,j)]
    a0,a1=a["loss"].clip(min=0),b["loss"].clip(min=0)
    own=.5*(a1-lookup(0,1)+lookup(1,0)-a0)
    gain=a1-a0
    change=r["action"][:,0]!=r["action"][:,1]
    same=r["scores"][:,0]==r["scores"][:,1]
    delta=r["action"][:,0]-r["action"][:,1]
    out=[]
    for label,sub in (("all",obs),("changed",change),("score_equal",same&change),
                      ("score_changed",~same&change),("W_faster",delta>0),("W_slower",delta<0),
                      ("same_schedule",~change)):
        take=obs&sub
        out.append(dict(subset=label,orders=int(take.sum()),own=float(own[take].sum()/obs.sum()),
               peers=float((gain[take]-own[take]).sum()/obs.sum()),gain=float(gain[take].sum()/obs.sum())))
    return out


def matched(r):
    d=settle(r,0)
    ok=r["complete"]
    out=[]
    for j,arm in enumerate(ARMS[1:],1):
        q=settle(r,j)
        take=np.minimum(d["qty"],q["qty"])
        residual=(1.-take)*r["end"]
        def adj(x):
            unit=np.divide(x["net"],x["qty"],where=x["qty"]>0,out=np.zeros_like(take))
            return ((1.-residual-unit*take)*1.e4).clip(min=0)
        gain=q["loss"].clip(min=0)-d["loss"].clip(min=0)
        part=adj(q)-adj(d)
        out.append(dict(ref=arm,common=float(take[ok].mean()),price=float(part[ok].mean()),
             amount=float((gain-part)[ok].mean()),gain=float(gain[ok].mean())))
    return out


def explain(kind,folder):
    r=load(kind)
    roster=names(kind)
    table=attribution(r,roster)
    match=matched(r)
    doc=json.loads((folder/"desk.json").read_text())
    save(folder,"switch",table)
    save(folder,"matched",match)
    steps=[]
    for c in doc["cases"]:
        ts,s=c["t"],c["asset"]
        z=tape(kind,s,c["utc"][:7],[ts])
        j=roster.index(s)
        ids=np.flatnonzero((r["t"]==ts)&(r["team"]==j%doc["teams"]))
        # Keep exact low-price decimals and the full sibling assignment, since
        # changing a different ticket can re-rank this order.
        c.update(arrival=float(z.price[0]),release=float(z.buffer[0]*z.price[0]),
                 terminal=float(z.end[0]*z.price[0]),team=[])
        for j,step in enumerate(c["steps"]):
            step["close"]=float(z.close[0,j,-1]*z.price[0])
        for i in ids:
            item=dict(s=roster[r["symbol"][i]],complete=bool(r["complete"][i]))
            for col,key in enumerate(("W","IPD")):
                k=r["action"][i,col]
                item[key]=float(r["scores"][i,col])
                item["r"+key[0]]=int(r["rank"][i,col])
                item["cash"+key[0]]=round(float(SIZE*r["main_cash"][i,k]*.9995),7)
                item["left"+key[0]]=round(float(SIZE*(1.-r["main_size"][i,k])*r["end"][i]),7)
            c["team"].append(item)
        for k in range(240):
            idx=(0,k//20,k%20)
            steps.append(dict(asset=s,t=ts,end=ts+300+15*(k+1),price=z.price[0],
                 low=z.low[idx]*z.price[0],close=z.close[idx]*z.price[0],high=z.high[idx]*z.price[0],
                 active_sells=z.selling[idx]))
    doc["switch"]=table
    doc["matched"]=[x for x in match if x["ref"] in ("TWAP","IPD","prior")]
    save(folder,"cases15",steps)
    (folder/'desk.json').write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    print(kind,"attribution",table[:4],"matched",doc["matched"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("sample",choices=SAMPLES)
    cli.add_argument("--out",type=Path,default=ROOT/"records")
    args=cli.parse_args()
    explain(args.sample,args.out/args.sample)
