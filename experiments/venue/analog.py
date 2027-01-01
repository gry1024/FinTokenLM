"""Estimate excess same-word agreement after matching on common price information."""
from venue_data import *
from language.lexicon import project
from engine.codec import assign
from context.levels import infer
from study.stats import paired
from scipy.spatial.distance import cdist

PRICE=np.array([k*16+j for k in range(4) for j in (3,4,5,6,7,12,13,14,15)])
TRADE=np.setdiff1d(np.arange(64),PRICE)
KEYS=('w','shape','vol')
STEPS=np.array([1,3,6,12])
K=5


def standard(x,lex):
    d=lex.d
    return ((x-d['xmean'])/d['xsd']).clip(-5.,5.)


def decode(x,lex,spec):
    n=x.shape[:2]
    x=x.reshape(-1,64)
    d=lex.d
    a=standard(x,lex)
    g=((project(a,d)-d['center'])*d['factor']).astype('f')
    return dict(w=assign(g,d['book']).reshape(n),shape=assign(a,d['shape']).reshape(n),
                vol=infer(spec['vol'],x)[0].reshape(n))


def segment(x,j):
    u=np.rint(x[:,16*np.arange(4)+j]*20*STEPS).astype('i2')
    return np.diff(u,axis=1,prepend=np.zeros_like(u[:,:1]))


def nearest(cost,days):
    # Retain the nearest window for each UTC date, then five distinct dates.
    candidates=[]
    rows=np.arange(len(cost))
    for day in np.unique(days):
        idx=np.flatnonzero(days==day)
        col=cost[:,idx[0]:idx[-1]+1]
        candidates.append(col.argmin(axis=1)+idx[0])
    pos=np.stack(candidates,axis=1)
    d=cost[rows[:,None],pos]
    order=np.argsort(d,axis=1,kind='stable')[:,:K]
    selected=pos[rows[:,None],order]
    ok=np.isfinite(d[rows,order[:,-1]])
    return selected,ok


def market(local,remote,t,m,lex,spec):
    x=local['x'][m]
    d=t//86400
    use=np.arange(0,len(t),12)
    ok=local['valid'][m,use]
    code={k:local[k][m] for k in KEYS}
    target={k:remote[k][m,use] for k in KEYS}
    outputs={}
    for k in KEYS:
        outputs[k+'.sync']=np.where(ok,code[k][use]==target[k],np.nan)
    near=np.abs(d[use,None]-d[None,:])>=2
    near&=local['valid'][m][None,:]
    r=local['r'][m].astype(int)
    body=np.sinh(x[:,52])
    rough=3*(r//4)+np.searchsorted([-.5,.5],body)
    def empirical(name,neighbors):
        supported=(neighbors.sum(1)>=12)&ok
        for key in KEYS:
            agreement=(code[key][None,:]==target[key][:,None]) & neighbors
            outputs[key+'.'+name]=np.where(supported,agreement.sum(1)/neighbors.sum(1).clip(min=1),np.nan)
    empirical('date',near)
    empirical('level',near&(rough[use,None]==rough[None,:]))
    a=standard(x,lex)
    for name,coords in (('full',np.arange(64)),('price',PRICE)):
        q=a[:,coords]
        cost=cdist(q[use],q,'sqeuclidean')/len(coords)
        cost[~near]=np.inf
        peer,support=nearest(cost,d)
        for key in KEYS:
            agreement=(code[key][peer]==target[key][:,None]).mean(1)
            outputs[key+'.'+name]=np.where(ok&support,agreement,np.nan)
        outputs['rms.'+name]=np.where(ok&support,np.sqrt(cost[np.arange(len(use))[:,None],peer]).mean(1),np.nan)
    # Keep all current price features, substitute the complete non-price
    # vector of each donor. Feasibility is necessary, never sufficient.
    activity=segment(x,11)
    changes=segment(x,13)
    minimum=np.maximum(changes[use],(activity[use]>0).astype('i2'))
    for k in range(4):
        cost[activity[None,:,k]<minimum[:,None,k]]=np.inf
    peer,support=nearest(cost,d)
    rows=np.arange(len(use))
    price_rms=np.sqrt(cost[rows[:,None],peer]).mean(1)
    outputs['rms.fixedPrice']=np.where(ok&support,price_rms,np.nan)
    mixed=x[peer].copy()
    mixed[:,:,PRICE]=x[use,None,:][:,:,PRICE]
    replaced=decode(mixed,lex,spec)
    for key in KEYS:
        agreement=(replaced[key]==target[key][:,None]).mean(1)
        same=(replaced[key]==code[key][use,None]).mean(1)
        outputs[key+'.fixedPrice']=np.where(ok&support,agreement,np.nan)
        outputs[key+'.invariant']=np.where(ok&support,same,np.nan)
    return outputs


def analyzed(samples,t):
    layers={k:np.stack([v[k] for v in samples],axis=1) for k in samples[0]}
    result={}
    for code in KEYS:
        view={}
        observed=layers[code+'.sync']
        for k in ('date','level','price','full','fixedPrice'):
            z=layers[code+'.'+k]
            mask=np.isfinite(z)
            a=np.where(mask,observed,np.nan)
            difference=paired(1-a,1-z,t,blocks=(168,))
            info=dict(n=int(mask.sum()),observed=np.nanmean(a),counter=np.nanmean(z),
                      gap=difference['absolute'],interval=difference['blocks']['168']['absolute'],
                      wins=difference['wins'],perMarket=np.nanmean(a-z,axis=0))
            if 'rms.'+k in layers:
                info['medianDistance']=np.nanmedian(layers['rms.'+k])
            if k=='fixedPrice':
                info['retained']=np.nanmean(layers[code+'.invariant'])
            view[k]=info
        result[code]=view
    return result


def run():
    lex,spec=vocab('blind'),load('blind')
    fields=['x','t','valid','r',*KEYS]
    base=read('exchange',fields)
    out={}
    for key in ('same','activity','local','reverse'):
        if key=='reverse':
            local,remote=base,read('same',fields)
        else:
            local,remote=read(key,fields),base
        samples=[market(local,remote,base['t'],j,lex,spec) for j in range(len(SYMS))]
        z=analyzed(samples,base['t'][::12])
        out[key]=z
        for code,stats in z.items():
            print(key,code,flush=True)
            for name,r in stats.items():
                print(name,r['n'],round(r['observed'],4),round(r['counter'],4),
                      round(r['gap'],4),np.round(r['interval'],4),r['wins'],flush=True)
        save(ROOT/'analogs.json',out)


if __name__=='__main__':
    import resource
    run()
    print('peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
