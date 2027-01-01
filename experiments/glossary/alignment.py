"""Recover the first calendar vocabulary without fitting on evaluation data."""
from observe import *
from scipy.optimize import linear_sum_assignment


def confusion(current,anchor):
    return np.bincount(32*current.astype('i8').ravel()+anchor.ravel(),minlength=1024).reshape(32,32)


def overlap(m):
    return 2*m/(m.sum(0)[None,:]+m.sum(1)[:,None]).clip(min=1)


def match(cost):
    return linear_sum_assignment(cost)[1]


def maps(current,anchor,calibration):
    m=confusion(calibration[:,:,0],calibration[:,:,-1])
    # Estimated on the two completed, pre-evaluation months of the source
    # markets. One-to-one naming maximizes macro F1, not raw coverage.
    names=match(-overlap(m))
    # The target basis is identical in every fit. The metric is frozen at
    # the first fold's scaling to avoid treating ordering as meaning.
    p=(current.d['profile'][:,None,:]-anchor.d['profile'][None,:,:])*anchor.d['factor']
    dist=np.sum(p*p,axis=2)
    return {'rank':np.arange(32),'center':match(dist),'count':match(-m),'overlap':names},m


def conditional_chance(z,mapping,mode):
    key=z[:,:,1].astype(int).ravel()
    if mode=='rn':
        key=32*key+z[:,:,3].ravel()
    def counts(x):
        return np.bincount(32*key+x.ravel(),minlength=(1+key.max())*32).reshape(-1,32)
    left=counts(mapping[z[:,:,0]])
    right=counts(z[:,:,-1])
    return float(((left*right).sum(1)/left.sum(1).clip(min=1)).sum()/len(key))


def evaluate(p,ref):
    book=vocab(p)
    def take(stage):
        with np.load(OUT/f'{p}-{stage}.npz') as z:
            return z['codes']
    cal=take('cal')
    routes,m=maps(book,ref,cal)
    test=take('test')
    x=confusion(test[:,:,0],test[:,:,-1])
    out={'period':p,'n':int(x.sum()),'cal':int(m.sum()),'maps':{},'methods':{}}
    for k,route in routes.items():
        perm=x[np.argsort(route)]
        count=int(perm.trace())
        f1=overlap(perm).diagonal()
        out['maps'][k]=route.tolist()
        out['methods'][k]=dict(correct=count,agreement=count/x.sum(),f1=float(f1.mean()))
        if k=='overlap':
            chance=conditional_chance(test,route,'rn')
            out['methods'][k].update(chance=chance,adjusted=(count/x.sum()-chance)/(1.-chance),
                r_chance=conditional_chance(test,route,'r'))
            out['cal_macro_f1']=float(overlap(m[np.argsort(route)]).trace()/32)
            out['word_f1']=f1.tolist()
            out['word_counts']=perm.sum(1).tolist()
            out['word_anchor_counts']=perm.sum(0).tolist()
            out['confusion']=perm
            out['assets_agree']=(route[test[:,:,0]]==test[:,:,-1]).mean(axis=1).tolist()
    return out


def run():
    anchor=vocab(PERIODS[0])
    rows=[]
    mats=[]
    for p in PERIODS:
        item=evaluate(p,anchor)
        mats.append(item.pop('confusion'))
        rows.append(item)
        print(p,item['n'],*(round(v['agreement'],4) for v in item['methods'].values()),
              round(item['methods']['overlap']['chance'],4),flush=True)
    # The first calendar fold is the identity by construction. Exclude it
    # from every comparative summary.
    scoring=rows[1:]
    n=sum(d['n'] for d in scoring)
    summary={}
    for name in rows[0]['methods']:
        win=sum(r['methods'][name]['correct'] for r in scoring)
        summary[name]=dict(agreement=win/n,correct=win,macro_f1=float(np.mean([r['methods'][name]['f1'] for r in scoring])))
    for k in ('chance','r_chance','adjusted'):
        summary['overlap'][k]=sum(r['n']*r['methods']['overlap'][k] for r in scoring)/n
    agg=np.sum(mats[1:],axis=0)
    for d in rows:
        for method,z in d['methods'].items():
            for k,v in z.items():
                if k!='correct':z[k]=round(v,6)
        d['word_f1']=np.round(d['word_f1'],5).tolist()
        d['assets_agree']=np.round(d['assets_agree'],5).tolist()
    results=dict(anchor=PERIODS[0],calibration='two completed training months before each fold',markets=CLIENTS,
                 n=n,summary=summary,periods=rows,aggregate=agg.tolist())
    write(ROOT/'annual.json',results)
    print(n,summary)


if __name__=='__main__':
    run()
