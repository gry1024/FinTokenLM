"""Open December only after freezing the questions and the calibration tables."""
from method import *
from engine.market import CACHE

BUDGET=(10,3,30)


def raw_cells(symbol,day):
    with np.load(CACHE/f"market/{symbol}-2026-12-{day:02}-cells.npz") as z:
        g=z["g"]
    if len(g)!=5760 or not np.array_equal(g[:,0]*15,DAY0+(day-1)*86400+np.arange(5760)*15):
        raise ValueError("cell times are not UTC grid")
    return g


def check_cells(gold):
    start=time.process_time()
    for i,s in enumerate(NEW):
        _,_,u=series(s,"blind")
        for day in range(1,31):
            m=raw_cells(s,day)[:,5:8].reshape(288,20,3)
            num,amt,net=m.sum(1).T
            frequent=(m[:,:,0]>0).sum(1)>=12
            max_n=m[:,:,0].max(1)/num.clip(1)
            max_q=m[:,:,1].max(1)/amt.clip(1e-8)
            flow=net/amt.clip(1e-8)
            y=np.column_stack(((amt>=u[1])&(max_q>=.6),(amt>=u[1])&(max_q<=.25)&frequent,
                               (num>=u[2])&(max_n>=.6),(num>=u[2])&(max_n<=.25)&frequent,
                               (amt>=u[1])&(flow>=.5),(amt>=u[1])&(flow<=-.5)))
            if not np.array_equal(y,gold[i,(day-1)*288:day*288]):
                raise ValueError((s,day,"15s and 5m facts disagree"))
    print("independent raw cell audit",round(time.process_time()-start,3),"CPU seconds",flush=True)


def take(v,pos):
    return np.take_along_axis(v,pos,axis=1)


def assess(ranks,actual,key,method,k,group):
    gold=actual[key]
    ids=ranks[method,key][:,:k]
    hit=take(gold,ids)
    opposite=take(actual[key[::-1]],ids)
    reverse=int(take(gold,ranks[method,key[::-1]][:,:k]).sum())
    maximum=int(np.minimum(gold.sum(1),k).sum())
    n=hit.size
    yes=int(hit.sum())
    common=dict(group=group,query=key,arm=method,k=k)
    out=dict(**common,checked=n,total=int(gold.sum()),maxHits=maximum,random=round(gold.mean()*n,3),
             hits=yes,false=n-yes,precision=round(yes/n,6),recall=round(yes/gold.sum(),6),
             ifReversed=reverse,wrongOrderOnly=int((~hit&opposite).sum()),both=int((hit&opposite).sum()),
             dates=len(set((ids//24).ravel().tolist())))
    return out,[dict(**common,asset=s,total=int(gold[j].sum()),hits=int(hit[j].sum()),
                     false=k-int(hit[j].sum()),ifReversed=int(gold[j,ranks[method,key[::-1]][j,:k]].sum()))
                for j,s in enumerate(NEW)]


def switch(ranks,actual,key,alt,group,k=10):
    gold=actual[key]
    def chosen(name):
        return rank(-ranks[name,key])<k
    w,base=chosen("W"),chosen(alt)
    def leave_day(r):
        order=ranks[r,key]
        ix=order[:,:k+24]
        return np.array([((ix//24!=day)&(np.cumsum(ix//24!=day,axis=1)<=k)&take(gold,ix)).sum()
                         for day in range(30)])
    gone=leave_day("W")-leave_day(alt)
    delta=((w&gold).sum(1)-(base&gold).sum(1))
    return dict(group=group,query=key,alternative=alt,
                switched=int((w&~base).sum()),won=int((w&~base&gold).sum()),lost=int((~w&base&gold).sum()),
                net=int(delta.sum()),better=int((delta>0).sum()),worse=int((delta<0).sum()),
                equal=int((delta==0).sum()),omitDayLow=int(gone.min()),omitDayHigh=int(gone.max()),
                omitMarketLow=int(delta.sum()-delta.max()),omitMarketHigh=int(delta.sum()-delta.min()))


def witness(i,h):
    s=NEW[i]
    g=raw_cells(s,h//24+1)[h%24*240:(h%24+1)*240]
    b,t,u=series(s,"blind")
    b=b[h*12:(h+1)*12]
    return dict(asset=s,t=DAY0+3600*h,units=u.tolist(),
                raw=[[int(r[5]),round(r[6],8),round(r[7],8)] for r in g],
                facts=[[round(q/u[1],5),round(peak,6),int(act),int(n),round(flow,6)]
                       for q,peak,act,n,flow in b[:,[5,23,14,4,6]]])


def examples(x,results,idx,gold):
    positions={a:np.argsort(rank(results[a,"AB"]),axis=1)+1 for a in METHODS}
    w,ipd=positions["W"],positions["IPD"]
    hit=gold["AB"]
    groups=[("extra",w,(w<=10)&(ipd>10)&hit),("miss",w,(w<=10)&(ipd>10)&~hit),
            ("lost",ipd,(ipd<=10)&(w>10)&hit),("reverse",w,(w<=10)&~hit&gold["BA"])]
    kept,seen=[],set()
    for key,ranked,mask in groups:
        cases=sorted((int(ranked[i,h]),int(h),NEW[i],int(i)) for i,h in zip(*np.where(mask)))
        for r,h,s,i in cases:
            if (s,h) in seen:
                continue
            seen.add((s,h))
            table=idx[i,h,:,:2]
            guess=max((float(table[j,0]*table[k,1]),j,k) for j in range(11) for k in range(j+1,min(12,j+7)))
            kept.append(dict(tag=key,**witness(i,h),score={a:round(float(results[a,"AB"][i,h]),7) for a in METHODS},
                rank={a:int(positions[a][i,h]) for a in METHODS},correct=bool(hit[i,h]),opposite=bool(gold["BA"][i,h]),
                ids=x[i,h*12:h*12+12][:,[0,1,2,4]].tolist(),ab=table.round(5).tolist(),guess=list(guess[1:])))
            break
    return kept


def run():
    x,y=panel(NEW,False)
    check_cells(y)
    codes=trit(y)
    if not np.array_equal(y,expand(codes)):
        raise ValueError("27-code check")
    (DB/"truth.gz").write_bytes(gzip.compress(codes.tobytes(),mtime=0))
    save("truth.json",dict(assets=NEW,start=DAY0,hours=720))
    z=y.reshape(len(NEW),720,12,6)
    gold={key:exact(z,key) for key in PAIRS}
    rows,assets,switches=[],[],[]
    examples_out=[]
    for group in ("base","source"):
        models=json.loads((DB/(group+".json")).read_text())
        results={}
        for method in METHODS:
            idx=project_index(x,models[method],method)
            if method=="W": w=idx
            for key in PAIRS:
                results[method,key]=order(idx,key)
        ranks={a:rank(v) for a,v in results.items()}
        for key in PAIRS:
            for method in METHODS:
                for k in BUDGET:
                    values,markets=assess(ranks,gold,key,method,k,group)
                    rows.append(values)
                    if k==10: assets.extend(markets)
                if method!="W":
                    switches.append(switch(ranks,gold,key,method,group))
        if group=="base":
            examples_out=examples(x,results,w,gold)
    sheet("retrieval.csv",rows)
    sheet("market.csv",assets)
    sheet("swaps.csv",switches)
    save("examples.json",examples_out)
    save("overview.json",dict(assets=NEW,atoms=NAMES,start=DAY0,hours=720,book=BOOK,
            main=[r for r in rows if r["k"]==10 and r["group"]=="base"],
            pairs=[r for r in switches if r["group"]=="base"]))
    for r in rows:
        if r["group"]=="base" and r["k"]==10:
            print(r["query"],r["arm"],r["total"],r["maxHits"],r["hits"],r["ifReversed"],r["wrongOrderOnly"])
    print("RSS MiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    run()
