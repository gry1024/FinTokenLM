"""Two selected episodes. Match time windows first, then compare spot trade tapes."""
from tape import HERE, US, at, cuts, panels, utc
import csv
import json
import math
import numpy as np

def unit(x, digits=8):
    return round(float(x), digits)


def price_rv(px):
    return unit(10000 * np.linalg.norm(np.diff(np.log(px))), 5)


def stamp(t):
    return utc(t)[11:].rstrip("0").rstrip(".")


def trade(row):
    return dict(time=stamp(row.time), id=int(row.seq), price=unit(row.p), qty=unit(row.qty), q=unit(row.q))


def volume(y):
    return dict(n=len(y), q=unit(y.q.sum(), 4))


def stats(y):
    return dict(**volume(y), low=unit(y.p.min()), high=unit(y.p.max()),
                vwap=unit(y.q.sum()/y.qty.sum())) if len(y) else dict(n=0, q=0, low=None, high=None, vwap=None)


def bins(x, a, b, period):
    """Half-open buckets. End marks strictly precede bucket boundaries."""
    t = np.arange(a, b + US, period * US)
    k = at(x, t)
    y = cuts(x, a, b)
    bucket_id = (y.time-a)//(period * US)
    count = np.bincount(bucket_id, minlength=len(t)-1)
    q = np.bincount(bucket_id, weights=y.q, minlength=len(count))
    n = np.bincount(bucket_id, weights=y.qty, minlength=len(count))
    vwap = np.divide(q, n, out=np.zeros_like(n), where=n>0)
    return t, k, count, q, vwap


def band(y, base, threshold):
    keep = y[y.p <= base * threshold + 1e-12]
    return dict(first=stamp(keep.time[0]) if len(keep) else None, **volume(keep))


def check_api(sym, x):
    records = json.loads((HERE / "spotchecks.json").read_text(encoding="utf8"))
    for group in records:
        if group["query"]["symbol"] != sym+"USDT":
            continue
        for row in group["result"]:
            k = x[np.searchsorted(x.seq, row["id"])]
            if not (k.seq==row["id"] and k.time//1000==row["time"] and k.p==float(row["price"])
                    and k.qty==float(row["qty"]) and k.q==float(row["quoteQty"])
                    and (k.side=="sell")==row["isBuyerMaker"]):
                raise ValueError("daily file and REST sample disagree")


def volume_test(x, c):
    # An illustrative sale of a previously full 1/16 sleeve, frozen in units at t.
    # Charge it 1% of historical aggressive sell flow only. No order-book inference.
    t = c["origin"] * US
    p0 = at(x,t).p
    sales = cuts(x,t+300*US,t+600*US)
    sales = sales[sales.side == "sell"]
    sizes = sales.qty * .01
    total = np.cumsum(sizes)
    def run(a):
        units = 625*(1-a)/p0
        if units <= 0:
            return None
        taken = np.minimum(sizes, np.maximum(0.,units-(total-sizes)))
        gross = np.dot(taken, sales.p)
        complete = np.searchsorted(total, units)
        return dict(requested=unit(units), filled=unit(taken.sum()),
                    fraction=unit(taken.sum()/units), proceeds=unit(gross,4),
                    vwap=unit(gross/taken.sum()) if gross else None,
                    done=stamp(sales.time[complete]) if complete<len(total) else None)
    return dict(at_t=unit(p0),sell=volume(sales),plan=run(c["models"]["R+W"]["a"]),
                certain=run(c["min_a"]),full=run(0.))


def one(c, venue, x, window, bars):
    start = c["origin"] * US
    a, b = start + 300*US, start + 3900*US
    y = cuts(x, a, b)
    t, k, n, q, vwap = bins(x, a, b, 15)
    last = price_rv(k.p)
    ix = int(np.argmin(y.p))
    low = y[ix]
    no_low = np.delete(x, np.searchsorted(x.seq,low.seq)).view(np.recarray)
    removed = price_rv(at(no_low, t).p)
    if venue == "Binance":
        check_api(c["asset"], x)
        assert math.isclose(last,c["actual_bp"],abs_tol=2e-5)
        assert math.isclose(k.p[-1]/k.p[0] - 1, c["price_return"], abs_tol=1e-8)
        # Check every 5m target strip directly from the daily file.
        for r in c["steps"]:
            if not 5 <= r["offset"] <= 65:
                continue
            end = r["t"] * US
            strip = cuts(x,end-300*US,end)
            assert len(strip)==r["n"] and abs(strip.q.sum()-r["q"])<.006
            assert abs(price_rv(at(x,np.arange(end-300*US,end+US,15*US)).p)-r["rv_bp"])<.00002
    for i in range(len(n)):
        bars.append(dict(asset=c["asset"],venue=venue,utc_end=utc(t[i+1])[:19],
            n=int(n[i]),q=unit(q[i]),vwap=unit(vwap[i]) if n[i] else "",
            previous=unit(k.p[i]),close=unit(k.p[i+1]),id=int(k.seq[i+1]),
            stale_s=unit((t[i+1]-k.time[i+1])/US,6)))
    shifted = []
    for offset in range(15):
        grid = np.r_[a,np.arange(a+(offset or 15)*US,b,15*US),b]
        shifted.append(price_rv(at(x,grid).p))
    # One alternative local mark. For empty buckets carry the prior mark.
    smoothed = np.r_[k.p[0],vwap]
    for i in np.flatnonzero(n==0):
        smoothed[i+1] = smoothed[i]
    sq = np.diff(np.log(k.p))**2
    focus = cuts(x,window,window + 300 * US)
    loc = (t[:-1]>=window)&(t[:-1]<window+300*US)
    initial = cuts(x,a,a+300*US)
    near = y[y.p<=low.p*1.05+1e-12]
    return dict(hour=stats(y), start=unit(k.p[0]), age=unit((a-k.time[0])/US,6),
        end=unit(k.p[-1]), ret=unit(k.p[-1]/k.p[0]-1),
        rv=last, rv_no_low=removed, rv_vwap=price_rv(smoothed),
        rv_phase=[unit(s,2) for s in shifted], empty=int(sum(n==0)),
        low=trade(low), after=trade(y[ix+1]), near=volume(near),
        near_secs=len(np.unique(near.time//US)), high=trade(y[np.argmax(y.p)]),
        minus10=band(y,k.p[0],.9), minus20=band(y,k.p[0],.8), minus50=band(y,k.p[0],.5),
        initial=stats(initial), capacity=unit(initial.q.sum()*.01,2),
        focus=dict(**stats(focus), rv_share=unit(sq[loc].sum()/sq.sum()),
                   at_least_2=volume(focus[focus.p>=2.]) if c["asset"]=="FIL" else None))


def snapshot(c, tapes, window, rows):
    """Compare only simultaneous seconds; a missing trade has no executable price."""
    mats={}
    for v,x in tapes.items():
        t, _, _, _, mats[v]=bins(x,window,window+300*US,1)
    ok = (mats["Binance"]>0)&(mats["Bybit"]>0)
    gap = np.divide(mats["Binance"],mats["Bybit"],out=np.ones(300),where=ok)
    peak = int(np.argmax(np.abs(np.log(gap))))
    for j in range(300):
        row = dict(asset=c["asset"],utc_start=utc(t[j])[:19])
        for v,x in tapes.items():
            strip = stats(cuts(x,t[j],t[j+1]))
            row.update({v+"_"+k:y for k,y in strip.items()})
        row["ratio"]=unit(gap[j]) if ok[j] else None
        rows.append(row)
    return dict(seconds=int(sum(ok)), over10=int(sum(np.abs(gap-1)>.1)),
        most=stamp(t[peak]), ratio=unit(gap[peak]), **{
            v:stats(cuts(x,t[peak],t[peak+1])) for v,x in tapes.items() })


def subset(c, venue, x, window, ticks):
    a = (c["origin"]+300) * US
    y = cuts(x,a,a+3600*US)
    b = cuts(x,window,window+300*US)
    events = dict(low=y[np.argmin(y.p)], focus_high=b[np.argmax(b.p)],
                  minus20=y[np.flatnonzero(y.p<=at(x,a).p*.8)[0]])
    for label,row in events.items():
        index=int(np.searchsorted(x.seq,row.seq))
        for shift in range(-2,3):
            r=x[index+shift]
            ticks.append(dict(asset=c["asset"],venue=venue,anchor=label,shift=shift,
                utc=utc(r.time),id=int(r.seq),price=unit(r.p),qty=unit(r.qty),q=unit(r.q),
                side=r.side,rpi=int(r.rpi) if r.rpi>=0 else ""))


def run():
    result=[];ticks=[];bars=[];seconds=[]
    for case,tapes in panels():
        first = next(row for row in case["steps"] if row["offset"]==0)
        # One window per episode. Select the 5m strip with maximum Binance RV.
        steps = [row for row in case["steps"] if 5<row["offset"]<=65]
        biggest = max(steps,key=lambda r:r["rv_bp"])
        window = (biggest["t"]-300)*US
        row = dict(asset=case["asset"],origin=case["origin"],utc=case["utc"],
                   start=case["start"],end=case["end"],window=stamp(window),
                   p=first["pW"],a=first["aW"],planned_sale=unit(625*(1-first["aW"]),2))
        for v,x in tapes.items():
            row[v]=one(case,v,x,window,bars)
            subset(case,v,x,window,ticks)
        row["peak_gap"]=snapshot(case,tapes,window,seconds)
        row["volume_test"]=volume_test(tapes["Binance"],case)
        # A short common clock around the first loss of 20% (PORTAL) or
        # the largest same-second deviation in the stress strip (FIL).
        center=(row["peak_gap"]["most"] if case["asset"]=="FIL"
                else row["Binance"]["minus20"]["first"][:8])
        marked=seconds[-300:]
        j=next(j for j,r in enumerate(marked) if r["utc_start"][11:]==center)
        row["seconds"]=[[r["utc_start"][11:]]+[r[v+"_"+k] for v in ("Binance","Bybit")
                            for k in ("vwap","n","q")]
                        for r in marked[max(0,j-15):j+16]]
        result.append(row)
        print(row["asset"],row["window"],row["peak_gap"])
    for title,rows in (("ticks",ticks),("bars",bars),("seconds",seconds)):
        with (HERE/(title+".csv")).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    data=dict(version=1,cases=result)
    (HERE/"evidence.json").write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n",encoding="utf8")


if __name__=="__main__":
    run()
