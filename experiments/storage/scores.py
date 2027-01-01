"""Previously scored direct-hour probabilities, paired on identical asset-hours."""
from common import CACHE,MONTHS,SAME,TABLE,V1,np,savecsv,peak
from study.stats import paired,holm


def frozen(group,m):
    p1,p2,p3=dict(client=(f"evaluation/{m}/client-transformer",f"same_price/{m}/client",f"combination/{m}/client"),
                  cohort=tuple(f"src/cohort/forecasts/{m}/{k}" for k in ("v1","same","context")),
                  blind=("src/language/score/blind","same_price/blind/client","combination/blind/client"))[group]
    with np.load(CACHE/(p1+".npz")) as a,np.load(CACHE/(p2+".npz")) as b,np.load(CACHE/(p3+".npz")) as c:
        t=a["t"]
        assets=a["symbols" if group=="blind" else "assets"]
        y=a["y"]
        for ref in b,c:
            alt=ref["y"]
            if alt.ndim==3:
                alt=alt[:,:,0]
            if not (np.array_equal(t,ref["t"]) and np.array_equal(assets,ref["assets"])
                    and np.allclose(y,alt,equal_nan=True)):
                raise ValueError("misaligned origins")
        p={k:a[k if group=="blind" else "p__"+k] for k in V1}
        p.update({k:b["p__"+k] for k in SAME})
        p.update({k:c["risk__"+v] for k,v in TABLE.items()})
        p["out32"]=p["word"]
        p["out16"]=p["word"].astype("f2").astype("f4")
        p["out8"]=np.rint(254*p["word"])/254.
        ok=np.isfinite(y)
        for k,q in p.items():
            if not np.array_equal(np.isfinite(q),ok):
                raise ValueError(f"score coverage mismatch in {group} {m} {k}")
        return t,assets,y,p


def measure(group):
    loss={}
    times=[]
    flips={}
    monthly=[]
    events=[]
    for m in (["blind"] if group=="blind" else MONTHS):
        t,names,y,p=frozen(group,m)
        times.append(t)
        events.append((y>1).sum())
        for k,v in p.items():
            score=(v.astype("d")-(y>1))**2
            loss.setdefault(k,[]).append(score)
            change=int(((v>=.1)!=(p["word"]>=.1)).sum())
            flips[k]=flips.get(k,0)+change
            monthly.append(dict(group=group,period=m,arm=k,n=np.isfinite(y).sum(),events=events[-1],
                                brier=np.nanmean(score),flips=change))
    t=np.concatenate(times)
    loss={k:np.vstack(v) for k,v in loss.items()}
    rows=[]
    for name,d in loss.items():
        stat=paired(loss["word"],d,t,blocks=(168,))
        test=stat["blocks"]["168"]
        rows.append(dict(group=group,arm=name,n=stat["n"],events=sum(events),brier=stat["reference"],
            gain=stat["percent"],low=test["percent"][0],high=test["percent"][1],p=test["p"],
            wins=stat["wins"],assets=stat["assets"],flips_if_quantized=flips[name] if name.startswith("out") else ""))
    family=[r for r in rows if r["arm"] in SAME]
    for row,adj in zip(family,holm([r["p"] for r in family])):
        row["same_holm"]=adj
    return rows,monthly


if __name__=="__main__":
    results=[]; bymonth=[]
    for group in ("client","cohort","blind"):
        rows,details=measure(group)
        results.extend(rows); bymonth.extend(details)
        print(group,rows[0]["n"],rows[0]["events"],peak())
        for r in rows:
            print(r["arm"],*(round(r[k],6 if k=="brier" else 3) for k in ("brier","gain","low","high")),
                  r["flips_if_quantized"])
    savecsv("scores.csv",results)
    savecsv("monthly.csv",bymonth)
