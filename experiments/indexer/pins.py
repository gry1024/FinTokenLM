"""Post-hoc. How much survives if we examine just one highlighted pair?"""
from method import *


def run():
    x,y=panel(NEW,False)
    z=y.reshape(len(NEW),-1,12,6)
    i,j=np.triu_indices(12,k=1)
    keep=(j-i<=6)
    i,j=i[keep],j[keep]
    coef=json.loads((DB/"base.json").read_text())
    rows=[]
    work=[]
    for method in METHODS:
        selected=np.zeros(z.shape[:2],int)
        verified=np.zeros_like(selected)
        idx=project_index(x,coef[method],method)
        for key in PAIRS:
            a,b=map(ORDER.index,key)
            top=rank(order(idx,key))[:,:10]
            assets=np.arange(len(NEW))[:,None]
            facts=z[assets,top]
            prob=idx[assets,top]
            value=prob[...,i,a]*prob[...,j,b]
            yes=facts[...,i,a]&facts[...,j,b]
            pins=np.argsort(value,axis=2,kind="stable")[:,:,::-1]
            hit=np.take_along_axis(yes,pins,axis=2)
            full=exact(z,key)[assets,top]
            assert np.array_equal(hit.any(2),full)
            selected[assets,top]+=1
            verified[assets,top]+=full
            rows.append(dict(arm=method,query=key,sent=top.size,full=int(full.sum()),
                     first=int(hit[:,:,0].sum()),three=int(hit[:,:,:3].any(2).sum()),
                     firstLeft=int(np.take_along_axis(facts[...,i,a],pins,axis=2)[:,:,0].sum()),
                     firstRight=int(np.take_along_axis(facts[...,j,b],pins,axis=2)[:,:,0].sum())))
        work.append(dict(arm=method,requests=int(selected.sum()),distinct=int((selected>0).sum()),
             valid_distinct=int((verified>0).sum()),all_wrong=int(((selected>0)&(verified==0)).sum()),
             three_or_more=int((selected>=3).sum())))
    sheet("pins.csv",rows)
    sheet("work.csv",work)


if __name__=="__main__":
    run()
