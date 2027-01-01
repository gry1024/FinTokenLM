"""Counterfactual generation only; uses the exact four-component checkpoint and clock."""
from cases import *
import resource
import time
import torch
from language.model import mix,eval_survival
from language.fit import SEEDS,read,ckpt
from language.generate import generate_token,update,Generator
from language.tape import clock

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
N=1024
BATCH=256

def draw(p,u):
    return (p.cumsum(-1)<u.unsqueeze(-1)).sum(-1).clamp_max(p.shape[-1]-1)

def partial(model,h,truth,length,u):
    ids=[]
    for j,(embed,head) in enumerate(zip(model.cond,model.heads)):
        if j<length:
            ids.append(truth[j].expand(h.shape[:-1]))
        h=h+.65*embed(ids[-1])
        if j+1>=length:
            logits=head(h)
            if j==0:
                logits[...,0]=torch.where(ids[0]!=0,-torch.inf,logits[...,0])
            y=draw(logits.softmax(-1),u[...,j+1])
            if j==1:
                y=torch.where(ids[0]==0,3,y)
            ids.append(y)
    return torch.stack(ids,-1)

def latent(model,h,scale,u):
    theta=model.i(h).float()
    dry=torch.sigmoid(theta[...,5]-3.)
    pars=mix(theta,scale,False)
    a,b,c,d,w=pars.unbind(-1)
    lo=torch.minimum(a-b*30,c-d*30)
    hi=torch.maximum(a+b*30,c+d*30)
    target=((u-dry)/(1-dry)).clamp(0,1-1.e-7)
    for _ in range(25):
        mid=(lo+hi)*.5
        left=((1-w)*torch.sigmoid((mid-a)/b)+w*torch.sigmoid((mid-c)/d))<target
        lo=torch.where(left,mid,lo)
        hi=torch.where(left,hi,mid)
    return torch.where(u<=dry,0.,((lo+hi)*.5).exp())

class Simulation:
    def __init__(self,meta,model,lex,seed,paths=N):
        self.name=meta["key"]
        self.m=model
        self.seed=seed
        self.paths=paths
        self.L=meta["history"]
        with np.load(OUT/(self.name+".npz")) as z:
            self.stamps=z["t"]
            self.calendar=torch.tensor(clock(z["t"])).unsqueeze(0)
            self.ids=torch.tensor(z["tokens"],dtype=torch.long).unsqueeze(0)
            self.v=torch.tensor(z["amp"],dtype=torch.float32)
            self.u=meta["unit"]
        self.peak_i=int(self.ids[0,self.L+1+int(torch.argmax(self.v[-12:])),0])
        self.table=torch.tensor(lex.d["amp"],dtype=torch.float32)
        self.rand=torch.rand((13,1,paths,7),generator=torch.Generator().manual_seed(seed+9127))
        self.history={}

    def prefix(self,n):
        if n not in self.history:
            inputs={"ids":self.ids[:,:self.L+n],"cal":self.calendar[:,:self.L+n]}
            h,kv=self.m.encoder(inputs)
            codes=inputs["ids"][0,-72:,0]
            self.history[n]=(h[:,-1,None],kv,self.m.amp[codes].square())
        return self.history[n]

    def readout(self,h,s,step):
        """Integrate over next I exactly before the discrete draw."""
        y=self.v[self.L+step]
        index=int(self.ids[0,self.L+step,0])
        p=self.m.amplitude(h,s)
        theta=self.m.i(h).float()
        pars=mix(theta,s,False)
        dry=torch.sigmoid(theta[...,5:]-3.)
        cut=torch.stack((y,torch.tensor(GATE))).clamp_min(1.e-8)
        raw=(1-dry)*eval_survival(pars,cut.log())
        survive=(self.table[:,:,None]>=cut[None,None,:]).float().mean(1)
        decoded=p@survive
        return torch.stack([p[...,index:].sum(-1),p[...,index],raw[...,0],decoded[...,0],
              raw[...,1],decoded[...,1],p[...,47],s,p[...,self.peak_i:].sum(-1)],dim=-1).reshape(-1,9)

    def one_step(self,step):
        h,_,past=self.prefix(step)
        s=self.scale(past.view(1,1,-1))
        return self.readout(h,s,step)[0].numpy()

    def scale(self,past):
        short=past[:,:,-12:].mean(-1).clamp_min(.03**2)
        long=past[:,:,-72:].mean(-1).clamp_min(.03**2)
        return short**.35 * long**.15

    def rollout(self,n,force=4):
        # Full known tokens are encoded together. Partial interventions generate omitted components.
        begin=n if force==4 else 0
        h0,kv,prior=self.prefix(begin)
        intensities=[]
        all_summary=[]
        all_latent=[]
        all_i=[]
        for off in range(0,self.paths,BATCH):
            rand=self.rand[:,:,off:off+BATCH]
            num=rand.shape[2]
            h=h0.expand(-1,num,-1)
            past=prior[None,None].expand(1,num,-1)
            trail=[None]*len(kv)
            amp=[]
            ii=[]
            moments=[]
            alt=[]
            for j in range(begin,13):
                scale=self.scale(past)
                if n==0:
                    moments.append(self.readout(h,scale,j))
                    alt.append(latent(self.m,h,scale,rand[j,...,0]))
                if j<n:
                    word=partial(self.m,h,self.ids[0,self.L+j],force,rand[j])
                else:
                    word=generate_token(self.m,h,scale,rand[j])
                ix=word[...,0]
                if j>=n:
                    amp.append(self.table[ix,(64*rand[j,...,4]).long()])
                    ii.append(ix)
                if j<12:
                    past=torch.cat((past[:,:,1:],self.m.amp[ix,None].square()),-1)
                    h,trail=update(self.m,word,self.calendar[:,self.L+j],j-begin,kv,trail)
            intensities.append(torch.stack(amp,-1)[0].numpy())
            all_i.append(torch.stack(ii,-1)[0].numpy())
            if n==0:
                all_summary.append(torch.stack(moments,1).numpy())
                all_latent.append(torch.stack(alt,-1)[0].numpy())
        y=np.concatenate(intensities)*self.u
        out=dict(values=y,ids=np.concatenate(all_i).astype(np.uint8))
        if n==0:
            means=np.concatenate(all_summary)
            out["steps"]=means.mean(0,dtype=float)
            # Rao-Blackwellize the first-entry probability. The buffer does not count as entry.
            first=(out["ids"][:,1:]>=self.peak_i)
            clean=np.c_[np.ones(len(first),bool),np.cumsum(first,axis=1)[:,:-1]==0]
            out["any_peak"]=np.array([(clean*means[:,1:,8]).sum(1).mean(),first.any(1).mean()])
            out["latent"]=np.concatenate(all_latent)*self.u
        return out

    def verify(self):
        # Independent spot-check against the official sampler at the original origin.
        model=Generator(self.m,Lexicon(),9127+self.seed)
        inputs={"ids":self.ids[:,:self.L],"cal":self.calendar[:,:self.L]}
        ids,b=model.sample(inputs,self.calendar[:,self.L:],self.paths)
        predicted=self.rollout(0)
        assert np.array_equal(ids[0,:,:,0].numpy(),predicted["ids"])
        assert np.allclose(b[0,:,:,0].numpy()*self.u,predicted["values"],atol=1.e-4)

@torch.inference_mode()
def process(meta,n=N,extended=True):
    start=time.perf_counter()
    name=meta["key"]
    lex=Lexicon()
    with np.load(OUT/f"{name}.npz") as z:
        peak=1+int(np.argmax(z["amp"][-12:]))
    levels=list(range(13))
    rows=[]
    for seed in SEEDS:
        model=read(ckpt("word",meta["fit"],seed),"cpu")
        s=Simulation(meta,model,lex,seed,paths=n)
        row={}
        row["teacher"]=np.stack([s.one_step(i) for i in range(13)])
        for r in levels if extended else [0]:
            outs=s.rollout(r)
            row[f"future_{r}"]=outs["values"].astype(np.float32)
            if r==0:
                for key in ["ids","steps","latent","any_peak"]:
                    row[key]=outs[key]
            if extended and r in {2,3,4,peak,peak+1}:
                row[f"only_i_{r}"]=s.rollout(r,1)["values"].astype(np.float32)
                row[f"only_ipd_{r}"]=s.rollout(r,3)["values"].astype(np.float32)
        rows.append(row)
        print(name,seed,round(time.perf_counter()-start,1),"s",round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),"MiB",flush=True)
    np.savez_compressed(OUT/f"{name}_roll.npz",**{k:np.stack([a[k] for a in rows]) for k in rows[0]})

if __name__=="__main__":
    full=json.loads((OUT/"inputs_full.json").read_text())
    short=json.loads((OUT/"inputs_short.json").read_text())
    if "--check" in sys.argv:
        with torch.inference_mode():
            meta=full[0]
            s=Simulation(meta,read(ckpt("word","fit",47),"cpu"),Lexicon(),47,paths=64)
            s.verify()
            for n in (1,3,4):
                print(n,np.quantile(np.linalg.norm(s.rollout(4,n)["values"],axis=1),.90))
            print("peak",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    else:
        for meta in full:
            process(meta)
        for meta in short:
            process(meta,extended=False)
