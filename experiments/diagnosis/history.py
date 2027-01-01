"""Secondary sensitivity: keep the word history, replace its scale by realized RV.

Also read the direct one-hour head before any of the 13 generated slots.
Only the 4 declared starting points are used. There is no model update.
"""
from roll import Simulation, SEEDS, read, ckpt, mix, eval_survival, torch
from cases import OUT, Lexicon, np, json, GATE
from analyze import q90, rms, write_csv

def mixture_stats(fits, unit, realized):
    pars=torch.cat(fits).reshape(-1,5).double()
    def tail(x):
        logx=torch.tensor([np.log(x/unit)],dtype=torch.float64)
        return float(eval_survival(pars,logx).mean())
    left,right=.0001,1.e7
    for _ in range(70):
        mid=(right+left)*.5
        if tail(mid)>.1:
            left=mid
        else:
            right=mid
    return mid,tail(GATE*unit),tail(realized)

@torch.inference_mode()
def main():
    records=json.loads((OUT/"audit.json").read_text())[:4]
    results=[]
    lex=Lexicon()
    for c in records:
        entry=next(k for k,row in enumerate(c["steps"]) if k>0 and row["codes"][0]>=c["steps"][c["peak"]]["codes"][0])
        fits=[[],[]]
        hazard=[[],[]]
        paths=[]
        for seed in SEEDS:
            model=read(ckpt("word",c["fit"],seed),"cpu")
            sim=Simulation(c,model,lex,seed)
            for j in (0,entry):
                h,kv,coarse=sim.prefix(j)
                end=sim.L+j
                # Closed history only. Generated terms always use their token's usual scale.
                precise=sim.v[end-72:end].square()
                for k,prior in enumerate((coarse,precise)):
                    scale=sim.scale(prior.view(1,1,-1))
                    if j==0:
                        fits[k].append(mix(model.hour(h).float(),scale,True))
                    else:
                        hazard[k].append(sim.readout(h,scale,j)[0,0].item())
                if j==0:
                    sim.history[0]=(h,kv,precise)
                    paths.append(sim.rollout(0)["values"])
        pred=rms(np.concatenate(paths)[:,1:])
        item=dict(case=c["key"],word_q90=c["baseline"]["q90"],exact_history_q90=q90(pred),
                  measured=c["actual"],before=c["prefixes"][entry]["through"],
                  teacher_entry=np.mean(hazard[0]),teacher_entry_exact_history=np.mean(hazard[1]))
        for k,suffix in enumerate(("direct","direct_exact")):
            p90,gate,event=mixture_stats(fits[k],c["unit"],c["actual"])
            item[suffix+"_q90"]=p90
            item[suffix+"_gate"]=gate
            item[suffix+"_actual"]=event
        results.append(item)
        print(item,flush=True)
    write_csv("history.csv",results)

if __name__=="__main__":
    main()
