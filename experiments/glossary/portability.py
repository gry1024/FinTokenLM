"""Can a word definition survive a new market and a new month?"""
from describe import *
from alignment import maps,confusion


def fingerprint(d,scale=None):
    z=d['codes']
    marks=z[:,:,0].ravel()
    r=z[:,:,1].ravel()
    obs=d['obs']
    x=transforms(obs.reshape(-1,obs.shape[-1]))
    x-=stats(r,x)[0][r]
    if scale is None:
        scale=x.std(0,dtype=float).clip(.02)
    x/=scale
    effect,n=stats(marks,x)
    return dict(effect=effect,n=n,scale=scale)


def broad(m,pred):
    # Translate each new ID to the likely three anchor labels. The ranking
    # is made once on calibration observations, never adjusted to the test.
    order=np.argsort(-m,axis=1,kind='stable')
    out={}
    for k in (1,2,3,5):
        out[str(k)]=int(np.take_along_axis(pred,order[:,:k],axis=1).sum())
    return out


def compare(train,test,order):
    selected=key_features(train)
    a=np.take_along_axis(train['effect'],selected,axis=1)
    z=np.argsort(order)
    b=np.take_along_axis(test['effect'][z],selected,axis=1)
    mask=(train['n']>=100)&(test['n'][z]>=100)
    agree=np.sign(a)==np.sign(b)
    return dict(n=int(mask.sum()),first=int(agree[mask,0].sum()),both=int(agree[mask].all(1).sum()),
                firstMask=np.where(mask,agree[:,0].astype('i'),-1).tolist())


def run():
    anchor=vocab(PERIODS[0])
    frozen=None
    entries=[]
    for period in PERIODS:
        cal=load_obs(period,'cal')
        w=vocab(period)
        assignment,m=maps(w,anchor,cal['codes'])
        current=fingerprint(cal)
        if frozen is None:frozen=current
        del cal
        tape=load_obs(period,'test')
        scores=fingerprint(tape,current['scale'])
        firstscale=fingerprint(tape,frozen['scale'])
        pred=confusion(tape['codes'][:,:,0],tape['codes'][:,:,-1])
        retrieval=broad(m,pred)
        entry=dict(period=period,n=int(pred.sum()),retrieval=retrieval,
                   own=compare(current,scores,np.arange(32)),
                   anchor={k:compare(frozen,firstscale,v) for k,v in assignment.items()})
        entries.append(entry)
        print(period,retrieval['3']/entry['n'],entry['own']['first'],entry['own']['n'],
              entry['anchor']['overlap']['first'],entry['anchor']['overlap']['n'],flush=True)
    def summarize(l):
        return {name:sum(a[name] for a in l) for name in ('n','first','both')}
    results={'own':summarize([k['own'] for k in entries]),'anchor':{},'rows':entries,
             'topK':{k:sum(x['retrieval'][k] for x in entries[1:]) for k in ('1','2','3','5')}}
    for method in entries[0]['anchor']:
        results['anchor'][method]=summarize([q['anchor'][method] for q in entries[1:]])
    write(ROOT/'portability.json',results)
    print(results['own'],results['anchor'],results['topK'])
if __name__=='__main__':run()
