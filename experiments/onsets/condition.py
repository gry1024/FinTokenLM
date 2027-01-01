"""Teacher-conditioned next-token and buffered-hour heads at observed five-minute times.

Each query reads 288 closed words at its hour anchor plus 0..12 revealed words.
Only actual observations up to that query are passed through causal attention.
No path or weight from a later period is used.
"""
from core import *
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from language.fit import read,ckpt
from language.model import mix,eval_survival

COLUMNS=("i32","i36","i40","i47","truth","hour","double","four")
@torch.inference_mode()
def infer(net,items,chunk=16):
    t,c,s=items
    token=torch.tensor(c,dtype=torch.long)
    calendar=torch.from_numpy(clock(t))
    scale=torch.from_numpy(s)
    outputs=[]
    for lo in range(0,N,chunk):
        ix=torch.arange(lo,min(lo+chunk,N))[:,None]*12+torch.arange(300)[None,:]
        # Only the last 13 query states are used, at hour+0..60.
        h=net.encoder(dict(ids=token[ix],cal=calendar[ix]))[0][:,287:]
        q=ix[:,287:]
        z=scale[q]
        prob=net.amplitude(h,z)
        exact=prob.gather(-1,token[q+1,:1]).squeeze(-1)
        p=[prob[...,i:].sum(-1) for i in (32,36,40,47)]
        pars=mix(net.hour(h).float(),z,True)
        tails=eval_survival(pars,torch.tensor([GATE,2*GATE,4*GATE]).log())
        outputs.append(torch.cat((torch.stack([*p,exact],-1),tails),-1).numpy())
    return np.concatenate(outputs,axis=0)

def main(demo=False):
    lex=Lexicon()
    assets=SOURCE[:1] if demo else SOURCE
    nets={(arm,seed): read(ckpt(arm,TRAIN,seed),"cpu").eval() for arm in ARMS for seed in SEEDS}
    for sym in assets:
        file=SCRATCH/f"teacher_{sym}.npz"
        if file.exists() and not demo:
            continue
        t,a,c,u=dev(sym,lex)
        s=anchor(lex.amp[c[:,0]])
        out={}
        for arm in ARMS:
            preds=[]
            for seed in SEEDS:
                y=infer(nets[arm,seed],(t,c,s))
                preds.append(y)
                if demo:
                    note(sym,arm,seed,y.shape,y[:,0,:].mean(0))
                    return
            out[arm]=np.stack(preds)
        temp=file.with_suffix(".tmp.npz")
        np.savez_compressed(temp,**out,columns=np.array(COLUMNS))
        temp.replace(file)
        note(sym)
if __name__=="__main__":
    main("--demo" in sys.argv)
