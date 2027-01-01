"""Aggregate forecast, oracle-intensity and true-prefix interventions in common bp."""
from cases import *
import csv
from language.tape import MAG
KEYS=("reach","exact","latent_tail","decoded_tail","latent_gate","decoded_gate","top_bin","scale","peak_i_reach")

def crps(x,y):
    # CRPS of the equally weighted discrete forecast. Units are bp.
    v=np.sort(np.asarray(x,dtype=float))
    w=(2*np.arange(len(v))+1-len(v))/len(v)
    return float(np.mean(np.abs(v-y)-w*v))

def summarize(values,actual,gate):
    x=np.asarray(values,dtype=float)
    quantiles=np.quantile(x,[.1,.5,.9,.99])
    return dict(crps=crps(x,actual),q10=float(quantiles[0]),q50=float(quantiles[1]),q90=float(quantiles[2]),
                q99=float(quantiles[3]),mean=float(x.mean()),gate=float((x>gate).mean()),
                double=float((x>2*gate).mean()),eight=float((x>8*gate).mean()),
                actual=float((x>=actual).mean()))

def rms(x):
    return np.sqrt(np.sum(np.asarray(x,dtype=float)**2,axis=-1))

def q90(x):
    return float(np.quantile(x,.9))

def audit(meta,lex,donors):
    tag=meta["key"]
    with np.load(OUT/f"{tag}.npz") as d:
        code=d["tokens"][-13:].astype(int)
        t=d["t"][-13:]
        u=float(d["u"])
        obs=d["amp"][-13:]*u
    with np.load(OUT/f"{tag}_roll.npz") as d:
        roll=dict(d)
    # Exact digital bins and an independent sample from their 64-point marginal decoders.
    ids=code[:,0]
    tab=lex.d["amp"]*u
    target=float(rms(obs[1:]))
    gate=GATE*u
    fn=lambda x:summarize(x,target,gate)
    rng=np.random.default_rng(53177)
    n=65536
    uniform=rng.random((n,13))
    actual_cells=tab[ids[None,:],(uniform*64).astype(int)]
    donor_cells=np.empty_like(actual_cells)
    for j,i in enumerate(ids):
        vals=donors[i]
        if not len(vals):
            donor_cells[:,j]=np.nan
        else:
            donor_cells[:,j]=vals[(uniform[:,j]*len(vals)).astype(int)]*u
    direct=roll["future_0"].reshape(-1,13)
    unrounded=roll["latent"].reshape(-1,13)
    decoded=rms(actual_cells[:,1:])
    simulated=rms(direct[:,1:])
    from_model=rms(unrounded[:,1:])
    main=fn(simulated)
    main["entry_anywhere"]=float(roll["any_peak"][:,0].mean())
    main["entry_anywhere_mc"]=float(roll["any_peak"][:,1].mean())
    main["entry_by_seed"]=roll["any_peak"][:,0].tolist()
    main["per_seed_q90"]=[q90(rms(x[:,1:])) for x in roll["future_0"]]
    raw_ids=np.where(unrounded>0,1+np.searchsorted(MAG*u,unrounded),0)
    simulated_ids=roll["ids"].reshape(-1,13)
    alt=fn(from_model)
    alt.update(rounded_disagreements=int((raw_ids!=simulated_ids).sum()),words=raw_ids.size)
    oracle=fn(decoded)
    oracle.update(minimum=float(rms(tab[ids[1:],0])),maximum=float(rms(tab[ids[1:],-1])),
                  rms=float(rms(lex.amp[ids[1:]]*u)),per_step_relative_median=(np.median(actual_cells,axis=0)/obs.clip(1.e-12)).tolist())
    whole=fn(rms(donor_cells[:,1:])) if np.isfinite(donor_cells[:,1:]).all() else None
    peak=int(np.argmax(obs[1:]))+1
    first=int(np.flatnonzero(obs[1:]>gate)[0])+1
    obs_peak=float(obs[peak])
    steps=[]
    for j in range(13):
        i=ids[j]
        free={k:float(v) for k,v in zip(KEYS,roll["steps"][:,j].mean(0))}
        true={k:float(v) for k,v in zip(KEYS,roll["teacher"][:,j].mean(0))}
        steps.append(dict(slot=j,end=int(t[j]),utc=iso(t[j]),codes=code[j].tolist(),measured=j>0,
                  block=float(obs[j]),fraction=float(obs[j]**2/target**2) if j>0 else None,
                  lower=float(MAG[i-2]*u) if i>=2 else 0.,upper=float(MAG[i-1]*u) if 1<=i<47 else None,
                  n_support=len(donors[i]),min_value=float(tab[i].min()),max_value=float(tab[i].max()),
                  median=float(np.median(tab[i])),decoder_q90=q90(tab[i]),p_within=float((tab[i]>=obs[j]).mean()),
                  free=free,true_prefix=true,free_q90=q90(direct[:,j]),latent_q90=q90(unrounded[:,j])))
    prefixes=[]
    if meta["history"]==288:
        for r in sorted([int(k.split("_")[-1]) for k in roll if k.startswith("future_")]+[13]):
            k=max(1,r)
            known=float(np.sum(obs[1:k]**2))
            measured=float(rms(obs[k:]))
            base=rms(direct[:,k:])
            pre_replaced=np.sqrt(known+base**2)
            oracle_rest=np.sqrt(known+rms(actual_cells[:,k:])**2)
            if r==13:
                residual=np.zeros(len(direct))
            else:
                residual=rms(roll[f"future_{r}"].reshape(len(direct),13-r)[:,k-r:])
            total=np.sqrt(known+residual**2)
            # Strict token-only intervention leaves even the known prefix at word precision.
            decoded_known=rms(actual_cells[:len(direct),1:k])
            token_only=np.sqrt(decoded_known**2+residual**2)
            part=dict(prefix=r,known_scored=k-1,through=iso(t[0]-300+r*300),
                      measured_share=known/target**2,remaining_actual=measured,
                      remaining_unconditioned_crps=crps(base,measured),
                      remaining_reforecast_crps=crps(residual,measured),
                      remaining_unconditioned_q90=q90(base),remaining_reforecast_q90=q90(residual),
                      original=main["q90"],replace_only=q90(pre_replaced),true_prefix=q90(total),
                      true_tokens=q90(token_only),oracle_suffix=q90(oracle_rest),target=target,
                      prefix_contribution=q90(pre_replaced)-main["q90"],
                      state_contribution=q90(total)-q90(pre_replaced),
                      missing_states=q90(oracle_rest)-q90(total),
                      within_bin=target-q90(oracle_rest))
            for intervention in ("only_i","only_ipd"):
                key=f"{intervention}_{r}"
                if key in roll:
                    v=rms(roll[key].reshape(len(direct),13-r))
                    part[intervention]=q90(np.sqrt(known+v**2))
                    part[intervention+"_residual"]=q90(v)
                    part[intervention+"_crps"]=crps(v,measured)
            assert abs(sum(part[key] for key in ("original","prefix_contribution","state_contribution",
                                                  "missing_states","within_bin"))-target)<1.e-6
            prefixes.append(part)
    return dict(**meta,gate=gate,actual_peak=obs_peak,peak=peak,first=first,baseline=main,
                latent=alt,oracle=oracle,whole_donor=whole,steps=steps,prefixes=prefixes,
                original_gap=target-main["q90"],forecast_to_oracle=oracle["q90"]-main["q90"],
                oracle_to_target=target-oracle["q90"],median_reconstruction_error=oracle["q50"]-target)

def write_csv(file,rows):
    with (OUT/file).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader(); w.writerows(rows)

def main():
    lex=Lexicon()
    with np.load(OUT/"donors.npz") as f:
        donors=[f[f"i{i}"] for i in range(48)]
    records=[]
    for group in ["full","short"]:
        cases=json.loads((OUT/("inputs_"+group+".json")).read_text())
        for meta in cases:
            record=audit(meta,lex,donors)
            records.append(record)
            print(meta["key"],*[round(record[k]["q90"],2) for k in ("baseline","latent","oracle","whole_donor")],
                  "p50",round(record["oracle"]["q50"],2),"actual",round(meta["actual"],2),flush=True)
    write("audit.json",records)
    write_csv("prefixes.csv",[dict(case=rec["key"],**row) for rec in records for row in rec["prefixes"]])
    steps=[]
    for rec in records[:4]:
        for row in rec["steps"]:
            data=dict(case=rec["key"])
            for k,x in row.items():
                if isinstance(x,dict):
                    data.update({k+"_"+s:v for s,v in x.items()})
                elif k=="codes":
                    data.update(zip("IPDW",x))
                else:
                    data[k]=x
            steps.append(data)
    write_csv("steps.csv",steps)

if __name__=="__main__":
    main()
