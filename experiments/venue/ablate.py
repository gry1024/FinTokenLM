"""Freeze the ID encoder but mask one input family before calibration and test."""
from venue_data import *
from transfer import labels, encode, compare, PRIOR
from analog import PRICE,TRADE,standard,project,assign
from study.stats import holm

def ids(x,lex):
    a=standard(x,lex)
    d=lex.d
    output={}
    for name,drop in [('price',TRADE),('transactions',PRICE),('full',[])]:
        z=a.copy()
        if len(drop):z[:,drop]=0
        v=((project(z,d)-d['center'])*d['factor']).astype('f')
        output[name]=assign(v,d['book'])
    return output


def train_ids(lex,original):
    rows=[]
    lo=interval('blind',-2)
    hi=interval('blind',0)
    for sym in producers('blind'):
        b,t,u=development('blind',sym)
        i=np.flatnonzero((t>=lo)&(t+3900<=hi))
        sl=slice(i[0]-90,i[-1]+14)
        x=prepare(b[sl],t[sl],u)[0][i-i[0]+90]
        rows.append(ids(x,lex))
    pack=group(rows)
    assert np.array_equal(pack['full'],original)
    return pack


def fit():
    ref=read('train',[*CATEGORICAL,*Q,'future'])
    cuts={k:np.quantile(ref[k],np.arange(1,n)/n) for k,n in Q.items()}
    if not (OUT/'ablated.npz').exists():
        byword=train_ids(vocab('blind'),ref['w'])
        np.savez(OUT/'ablated.npz',**byword)
    byword=read('ablated')
    z=labels(ref,cuts)
    y=(ref['future']>1).ravel()
    tables={}
    for k,view in byword.items():
        table={}
        for key in ('r','r+w','r+h','r+h+w'):
            index=encode({**z,'w':view},key).ravel()
            n=32**(key.count('+')+1)
            support=np.bincount(index,minlength=n)
            hit=np.bincount(index,weights=y,minlength=n)
            if key=='r':
                p=np.where(support>0,hit/support.clip(min=1),y.mean())
            else:
                parent=table[key.rsplit('+',1)[0]]
                p=(hit+PRIOR*np.repeat(parent,32))/(support+PRIOR)
            table[key]=p
        tables[k]=table
    return cuts,tables


def analyze(scheme,cuts,tables):
    lex=vocab('blind')
    obs=read(scheme,[*CATEGORICAL,*Q,'x','actual','valid','t'])
    orig=read('pred-'+scheme)
    z={k:v[:,::12] for k,v in labels(obs,cuts).items()}
    x=obs['x'][:,::12]
    word={k:v.reshape(x.shape[:2]) for k,v in ids(x.reshape(-1,64),lex).items()}
    assert np.array_equal(word['full'],z['w'])
    pred={}
    use=orig['valid']
    for path in ('r+w','r+h+w'):
        for label,v in word.items():
            pred[path+'.'+label]=tables[label][path][encode({**z,'w':v},path)].T
        np.testing.assert_allclose(pred[path+'.full'],orig[path],atol=1.e-12,rtol=0.)
    y=orig['actual']>1.
    scores={k:np.where(use,(p-y)**2,np.nan) for k,p in pred.items()}
    out=dict(models={k:np.nanmean(v) for k,v in scores.items()},pairs={},retained={})
    for label,v in word.items():
        out['retained'][label]=float((v==z['w'])[use.T].mean())
    for path in ('r+w','r+h+w'):
        for label in ('price','transactions'):
            a,b=path+'.full',path+'.'+label
            q=compare(scores[a],scores[b],orig['t'])
            out['pairs'][a+'/'+b]=q
            print(scheme,path,label,round(q['percent'],3),np.round(q['blocks']['168']['percent'],3),q['wins'],flush=True)
    return out


if __name__=='__main__':
    import resource
    cuts,tables=fit()
    results={k:analyze(k,cuts,tables) for k in ('exchange','same','activity')}
    save(ROOT/'masking.json',results)
    print('peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
