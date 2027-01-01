"""Small dashboard extract. Select exactly the largest normalized outcome in each panel."""
from policy import *
from inputs import COMBO, GATE, PRIOR, load, vocab, inputs, interval
from context.readout import issue

def f(x,n=8):
    return round(float(x),n)

def source_laws(data,period,j):
    result={}
    with np.load(COMBO/period/"risk-law.npz") as tab:
        for name,k in CODES.items():
            ids=tuple(data[a] for a in k.split("+"))
            values=tab[k][ids]
            result[name]=dict(p=values[:,2],support=int(values[j,0]),events=int(values[j,1]))
    return result

def one(part):
    d=output(part); a=plans(d)
    i,j=np.unravel_index(np.argmax(d["y"]),d["y"].shape)
    asset=str(d["assets"][j]); origin=int(d["t"][i])
    mo=d["month"][i];period=d["months"][mo]
    coeff=d["train_main"][mo]
    (m0,s0),(m1,s1)=coeff
    gate=float(d["gate"][i,j])
    y=float(d["y"][i,j])
    raw=inputs(period,"client",asset)
    b,t,u=raw
    # The issue() path is the exact same 5-minute causal feature and frozen-code path.
    # The off-hour calls are retrospective reconstructions, not original signals.
    q=issue(raw,origin-3600,origin+7200+3900,300,vocab(period),load(period))
    k0=int(np.searchsorted(q["t"],origin))
    laws=source_laws(q,period,k0)
    signals={name:mixture(record["p"][:,None],np.broadcast_to(coeff,(len(q["t"]),2,2)))[:,0]
             for name,record in laws.items()}
    steps=[]
    stamps=np.searchsorted(t,q["t"])
    price=100*np.exp((np.cumsum(b[stamps,0])-b[stamps[:k0+1],0].sum())/1.e4)
    for k,pl in enumerate(stamps):
        h=int(q["t"][k]); offset=int((h-origin)//60)
        start=stamps[k0]+2
        current=None if offset<5 or offset>65 else f(np.linalg.norm(b[start:pl+1,11]),5)
        step=dict(offset=offset,t=h,utc=stamp(h),archived=h%3600==0,price=f(price[k],5),
            ret_bp=f(b[pl,0],5),rv_bp=f(b[pl,11],5),cum_bp=current,q=f(b[pl,5],2),n=int(b[pl,4]),
            prev=f(np.linalg.norm(b[pl-11:pl+1,11])/gate),future=f(q["y"][k,0]),
            R=int(q["past"][k]),W=int(q["word"][k]),vol=int(q["vol"][k]),
            pR=f(laws["R"]["p"][k]),pW=f(laws["R+W"]["p"][k]),pV=f(laws["R+vol"]["p"][k]),
            aW=f(signals["R+W"][k]),aR=f(signals["R"][k]))
        if step["archived"]:
            idx=int(np.searchsorted(d["t"],h))
            assert d["t"][idx]==h
            for name in CODES:
                assert abs(laws[name]["p"][k]-d["p_"+name][idx,j])<1.e-6
            step.update(pTrade=f(d["p_trade"][idx,j]),pTW=f(d["p_T-W"][idx,j]),
                        pLocal=f(d["p_local"][idx,j]),pJoint=f(d["p_joint"][idx,j]))
        steps.append(step)
    models={}
    for name in P_NAMES:
        h=dict(p=f(d["p_"+name][i,j]),a=f(a["mixed",name][i,j]),
               used=f(a["mixed",name][i,j]*y),half=f(a["half",name][i,j]),
               native=f(a["native",name][i,j]) if ("native",name) in a else None)
        if name in laws: h.update(support=laws[name]["support"],events=laws[name]["events"])
        models[name]=h
    for name in ("prev","dual","full"):
        models[name]=dict(p=None,a=f(a["passive",name][i,j]),used=f(a["passive",name][i,j]*y))
    universe=[]
    for ix,s in enumerate(d["assets"]):
        universe.append(dict(asset=str(s),prev=f(d["prev"][i,ix]),y=f(d["y"][i,ix]),
            p=f(d["p_R+W"][i,ix]),a=f(a["mixed","R+W"][i,ix]),
            used=f(a["mixed","R+W"][i,ix]*d["y"][i,ix]),
            price_return=f(np.expm1(d["net"][i,ix]/1e4))))
    total=np.maximum(a["mixed","R+W"]*d["y"]-1,0)**2
    return dict(sample=part,asset=asset,origin=origin,utc=stamp(origin),start=stamp(origin+300),
         end=stamp(origin+3900),gate_bp=f(gate),actual_bp=f(y*gate),y=f(y),previous=f(d["prev"][i,j]),
         price_return=f(np.expm1(d["net"][i,j]/1e4)),tokens={k:steps[k0][k] for k in ("R","W","vol")},
         table_prior=PRIOR,calibration=[stamp(interval(period,-2)),stamp(interval(period,0))],
         moments=dict(m0=f(m0,12),s0=f(s0,12),m1=f(m1,12),s1=f(s1,12)),
         min_a=f(m1/s1),min_used=f(y*m1/s1),start_cut=f(size_switch(coeff)),
         hindsight_max_safe=f(min(1.,1./y)),share_excess=f(total[i].sum()/total.sum()),
         share_one=f(total[i,j]/total.sum()),models=models,peers=universe,steps=steps)

if __name__=="__main__":
    values=[one(k) for k in SPLITS]
    (OUT/"cases.json").write_text(json.dumps(dict(version=1,cases=values),ensure_ascii=False,
        allow_nan=False,separators=(",",":"))+"\n",encoding="utf8")
    for row in values:
        print(row["asset"],row["utc"],row["tokens"],row["models"]["R+W"],row["min_used"],row["share_excess"])
