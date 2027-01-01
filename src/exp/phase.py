"""Counterfactual: a public calendar versus supervised paths at fixed network forecasts."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from exp.rank_words import prepare,source,ranks,decode,apply,gain
from exp.curves import curves,distill
from engine.market import GATE,BASE

def clock(t,minutes):
    return ((t+minutes*30)//(minutes*60))%(1440//minutes)
def clockmap(ca,ev,res,minutes=60,prior=180):
    c=clock(ca['t'],minutes);x=clock(ev['t'],minutes)
    tab=decode(res,c,prior)
    return tab[c],tab[x]
def compare(ev,method,z):
    a=gain(ev,z)
    print(f"{method:24}"+" ".join(f"{n:+.3f}" for n in a),flush=True)

def conditional(v,i):
    result=np.zeros_like(v,dtype=float)
    for a in np.unique(i):
        use=i==a
        result[use]=ranks(v[use])
    return result

def run():
    tr,ca,ev=prepare()
    res=ranks(ca['rank'])
    raw=ev['p']
    for m in (20,60,120,180,240,360,720):
        c,e=clockmap(ca,ev,res,m)
        compare(ev,f"clock-{m}",apply(raw,e))
    c,e=clockmap(ca,ev,res)
    b0=apply(raw,e)
    v=conditional(ca['rank'],clock(ca['t'],60))
    for method in ('delta:2','sham','plain','shape'):
        _,_,j,k=source(tr,ca,ev,method,16)
        z,w=curves(j,k,res,6)
        book,_,ids=distill(z,w,8)
        q=apply(raw,book,ids)
        compare(ev,method+'-raw',q)
        compare(ev,method+'-average',.5*(q+b0))
        x,y=curves(j,k,v,6)
        bn,a,code=distill(x,y,8)
        compare(ev,method+'-neutral',apply(raw,bn,code))
        compare(ev,method+'-after-clock',apply(b0,bn,code))
        compare(ev,method+'-then-clock',apply(apply(raw,bn,code),e))
    print('non-time input controls',flush=True)
    keep=[i for i,s in enumerate(tr['names']) if not s.startswith("utc")]
    from exp.rank_words import split_tree,decode,apply as decode_apply
    a={**tr,'x':tr['x'][:,keep]}
    for labels in ('delta:2','sham'):
        y=[]
        for seed in [4,18,26,51,975,923]:
            tt=split_tree(a,labels,16,seed)
            y.append((tt.apply(ca['x'][:,keep]),tt.apply(ev['x'][:,keep])))
        j,k=[np.column_stack(z) for z in zip(*y)]
        for title,l in [('orig',res),('neutral',v)]:
            x,w=curves(j,k,l,6)
            tab,_,ids=distill(x,w,8)
            compare(ev,labels+'-'+title,apply(raw,tab,ids))
            compare(ev,labels+'-'+title+'-clock',apply(b0,tab,ids))

if __name__=='__main__':run()

