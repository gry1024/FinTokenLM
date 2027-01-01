"""Secondary analysis with the existing, frozen four-position reader."""
from venue_data import *
from transfer import compare
from grammar import compact
from scipy.special import expit

ARMS=[('w','ipd'),('w','bag'),('w','slope'),('w','shuffle'),('w','tuples'),
      ('shape','slope'),('vol','slope')]
SCHEMES=('exchange','same','activity')


def prepare_panel(label,cuts=None):
    tags=['seq_'+k for k in ('w','shape','vol','i','p','d')]
    d=read(label,tags+['speed','short','future','r','t','actual','valid'])
    train=label=='train'
    stride=4 if train else 12
    sel=lambda k:d[k][:,::stride].ravel()
    if train:
        cuts={k:np.quantile(sel(k),np.arange(1,n)/n)
              for k,n in [('speed',8),('short',4)]}
    h=4*np.searchsorted(cuts['speed'],sel('speed'))+np.searchsorted(cuts['short'],sel('short'))
    p={k[4:]:d[k].reshape(-1,12) for k in tags}
    p.update(h=h.astype('u1'),r=sel('r'),y=(sel('future')>1).astype('u1'))
    if train:
        t=interval('blind',-2)+np.arange(d['seq_w'].shape[1])*1200
    else:
        t=d['t'][::12]
    p['t']=np.tile(t,d['r'].shape[0])
    return p,cuts


def make():
    lex,spec=vocab('blind'),load('blind')
    if not (OUT/'book.npz').exists():
        book=compact.book((development('blind',s) for s in producers('blind')),
                          interval('blind',-3),interval('blind',-2),lex,spec)
        np.savez(OUT/'book.npz',**book)
    book=read('book')
    train,cuts=prepare_panel('train')
    tests={k:prepare_panel(k,cuts)[0] for k in SCHEMES}
    store={k:{} for k in SCHEMES}
    for tag,method in ARMS:
        name=tag+'.'+method
        x,transform=compact.design(train,book,tag,method)
        w=compact.tr.fit(x,train['y'])
        del x
        for label,panel in tests.items():
            z,_=compact.design(panel,book,tag,method,transform)
            p=expit(z@w[:-1]+w[-1])
            store[label][name]=p.reshape(len(SYMS),-1).T
        print(name,'fitted',flush=True)
    for k,results in store.items():
        np.savez(OUT/f'sequence-{k}.npz',**results)


def report():
    output={}
    for scheme in SCHEMES:
        left=read('sequence-'+scheme)
        right=read('sequence-'+('exchange' if scheme=='same' or scheme=='activity' else 'same'))
        d=read('pred-'+scheme,['valid','actual','t'])
        y=d['actual']>1
        p={**left,**{'half.'+k:(v+right[k])*.5 for k,v in left.items()}}
        loss={k:np.where(d['valid'],(v-y)**2,np.nan) for k,v in p.items()}
        pairs={}
        for key in [k for k in left if k!='w.slope']:
            pairs[key]=compare(loss['w.slope'],loss[key],d['t'])
        for key in ('w.slope','half.w.ipd','half.vol.slope','half.shape.slope'):
            pairs['half/'+key]=compare(loss['half.w.slope'],loss[key],d['t'])
        output[scheme]=dict(models={k:np.nanmean(v) for k,v in loss.items()},pairs=pairs)
        for key,v in pairs.items():
            print(scheme,key,round(v['percent'],3),np.round(v['blocks']['168']['percent'],3),v['wins'])
    save(ROOT/'sequence.json',output)


if __name__=='__main__':
    import resource
    if not (OUT/'sequence-activity.npz').exists():make()
    report()
    print('peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
