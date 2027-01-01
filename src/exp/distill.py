"""Train the causal two-component forecast, independent of codebook fitting."""
import os
import sys
import json
import math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from engine.market import CACHE,ROOT,BASE,GATE,save
from engine.law import channels,infer,absolute,curve,survival,quantiles
from exp.panel import Panel
from exp.trial import score,brief

def mixture(u):
    mu=.30*u[:,0]
    scale=.035+.18*F.softplus(u[:,1])
    center=mu+.06+.55*F.softplus(u[:,2])
    spread=.05+.32*F.softplus(u[:,3])
    w=.025+.65*torch.sigmoid(u[:,4]-1.25)
    return torch.stack([mu,scale,center,spread,w],dim=1)

def loss(y,gate,params,coef):
    mu,b,c,d,mix=params.T
    left=(mu-y)/b
    right=(c-y)/d
    la=-F.softplus(left)-F.softplus(-left)-b.log()+torch.log1p(-mix)
    lb=-F.softplus(right)-F.softplus(-right)-d.log()+mix.log()
    nll=-torch.logaddexp(la,lb)
    # Every offset and gate use the identical law, including the deployment alert.
    delta=gate[:,None]+torch.tensor([-.55,-.22,0.,.18,.45,.8,1.2],device=y.device)
    a=(1-mix[:,None])*torch.sigmoid((mu[:,None]-delta)/b[:,None])
    z=mix[:,None]*torch.sigmoid((c[:,None]-delta)/d[:,None])
    pr=(a+z).clamp(.000001,.999999)
    truth=(y[:,None]>delta).float()
    bce=F.binary_cross_entropy(pr,truth,reduction="none")
    penalty=2*((pr[:,2]-truth[:,2])**2)
    return (nll+coef*(bce.mean(1)+.5*bce[:,2]+penalty)).mean()

def fit(p,tr,mode="mix",coef=1.5,seed=90,epochs=15,drop=.18,width=48,watch=None,batch=1024,device='cpu'):
    torch.manual_seed(seed)
    net_args=(mode,coef,seed,epochs,drop,width)
    x,a,names=channels(p.X[tr],p.names,mode)
    mu,sd=x.mean(0,dtype='d'),np.maximum(x.std(0,dtype='d'),.015)
    to=lambda z:torch.tensor(z,dtype=torch.float32,device=device)
    x=to(((x-mu)/sd).clip(-4,4))
    y=to(np.log(np.maximum(p.Y[tr,0],.06)/a))
    gate=to(np.log(GATE/a))
    net=nn.Sequential(nn.Linear(len(names),width),nn.SiLU(),nn.Dropout(drop),nn.Linear(width,width//2),
                      nn.SiLU(),nn.Dropout(drop*.6),nn.Linear(width//2,5)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.035)
    # A fixed schedule permits equal training budgets in all ablations.
    def snapshot():
        return dict(mode=mode,names=names,mean=mu.tolist(),sd=sd.tolist(),args=net_args,
            layers=[(m.weight.detach().cpu().tolist(),m.bias.detach().cpu().tolist()) for m in net if isinstance(m,nn.Linear)])
    for ep in range(epochs):
        opt.param_groups[0]["lr"]=.0003+.004*(1+math.cos(ep*math.pi/epochs))/2
        net.train()
        for j in torch.randperm(len(x),device=device).split(batch):
            obj=loss(y[j],gate[j],mixture(net(x[j])),coef)
            opt.zero_grad(set_to_none=True)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),max_norm=1.5)
            opt.step()
        if watch is not None and ep in [1,3,7,11,19,29,epochs-1]:
            watch(ep,snapshot())
    return snapshot()

def report(p,d,z,label):
    prob=survival(z,np.log(GATE))
    brief(label,score(prob,p.event[d],p.a,p.core[d]))
    if not label.startswith('ep'):
        q=quantiles(z,[.50,.9,.95,.99])
        print('cover', label, np.round(np.mean(p.Y[d,:1]<q,axis=0),4),flush=True)

def run(modes):
    p=Panel()
    w,r,d=p.fold()
    tr=p.between("2026-09-01","2026-11-05")
    for mode in modes:
        def callback(ep,spec):report(p,d,infer(spec,p.X[d],p.names),f'ep{ep+1} {mode}')
        spec=fit(p,tr,mode=mode,epochs=20,watch=callback)
        (CACHE/'fields'/f"net-{mode}.json").write_text(json.dumps(spec))
        report(p,d,infer(spec,p.X[d],p.names),mode)

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):run(sys.argv[1:] or ["mix","har","kplus","plain","k","stable","physical","relative","wide"])

