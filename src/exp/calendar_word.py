"""What would remain if everyone received the average word for that time of day?"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from exp.rank_words import prepare,source,ranks,decode,apply,gain,split_tree,S
from exp.curves import curves,distill
from exp.phase import clock,compare
from engine.market import GATE

def projection(c,t,u,m=60,weekend=False):
    a,b=[clock(v,m)+int(weekend)*((v//86400+3)%7>=5)*(1440//m) for v in (t,u)]
    table=np.zeros((int(1440//m)*(int(weekend)+1),c.shape[1]))
    np.add.at(table,a,c)
    n=np.bincount(a,minlength=len(table))
    table=(table+5*S)/(n[:,None]+5)
    return table[b]

def main():
    tr,ca,ev=prepare()
    v=ranks(ca['rank'])
    raw=ev['p']
    target=ev["y"]
    for label,tags in [('all',None),('time',('utc',)),('scale',('utc','scale','timeShare','mu','sigma','diff','tail','mix','dispersion','gate'))]:
        if tags is None:
            _,_,j,k=source(tr,ca,ev,'delta:2',16)
            names=tr['names']
        else:
            fs=[i for i,x in enumerate(tr['names']) if x.startswith(tags)]
            a={**tr,'x':tr['x'][:,fs]}
            output=[]
            for seed in (4,18,26,51,975,923):
                learn=split_tree(a,'delta:2',16,seed)
                output.append((learn.apply(ca['x'][:,fs]),learn.apply(ev['x'][:,fs])))
            j,k=[np.column_stack(z) for z in zip(*output)]
        x,w=curves(j,k,v,6)
        book,read,ids=distill(x,w,8)
        compare(ev,label+' folded',apply(raw,book,ids))
        compare(ev,label+' exact',apply(raw,w))
        for dt in (20,60,120):
            for we in (0,1):
                r=projection(book[read],ca['t'],ev['t'],dt,we)
                compare(ev,f"{label}-clock{dt}-we{we}",apply(raw,r))

if __name__=='__main__':main()
