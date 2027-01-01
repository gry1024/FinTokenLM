"""Simultaneous price-path and activity matching, with all outcomes kept."""
from observe import *

KINDS=('r','w','shape','n','ratio','vol','manual')
CUTS={'level':1.10,'trades':1.25,'long':1.25,'path':.40,'end':.30}

def manual(obs):
    f=lambda k:obs[...,INDEX[k]]
    tags=[f('active')<.25,abs(f('body'))>=1.,f('jump')>=.25,f('pace')>=1.3,f('heat')>=1.3]
    return sum((1<<i)*flag.astype('u1') for i,flag in enumerate(tags))


def calibration(data):
    ids=data['codes'].reshape(-1,data['codes'].shape[-1])
    y=data['y'].reshape(-1,len(EVENTS))
    r=ids[:,1].astype('i8')
    count=lambda v:np.bincount(v,minlength=1024)
    sums=lambda key:np.stack([np.bincount(key,weights=col,minlength=1024) for col in y.T],axis=1)
    n=count(r)
    past=np.where(n[:,None]>0,sums(r)/n.clip(min=1)[:,None],y.mean(0))[:32]
    cal={'r':np.repeat(past[:,None,:],32,axis=1)}
    descriptors=[ids[:,i] for i in (0,2,3,4,5)]+[manual(data['obs']).ravel()]
    for name,value in zip(KINDS[1:],descriptors):
        ix=32*r+value
        observed=sums(ix).reshape(32,32,-1)
        freq=count(ix).reshape(32,32,1)
        cal[name]=(observed+128*past[:,None,:])/(freq+128)
        if name=='w':
            cal['counts']=freq[:,:,0]
    return cal


def predict(cal,ids,hand):
    r=ids[:,1].astype(int)
    other=[r]+[ids[:,i] for i in (0,2,3,4,5)]+[hand]
    return np.stack([cal[name][r,key] for name,key in zip(KINDS,other)],axis=2)


def matched(data):
    r=data['codes'][:,:,1]
    obs=data['obs']
    x=data['path']
    items=[]
    for i in range(len(r)-1):
        for j in range(i+1,len(r)):
            valid=np.nonzero(r[i]==r[j])[0]
            if not len(valid):continue
            ds=[]
            for code in ('level','trades','long'):
                a=obs[i,valid,INDEX[code]].astype(float)
                b=obs[j,valid,INDEX[code]].astype(float)
                ds.append(np.maximum(a,b)/np.maximum(np.minimum(a,b),1e-12))
            v,n,long=ds
            ok=(v>=1)&(n>=1)&(v<=CUTS['level'])&(n<=CUTS['trades'])
            ok&=(obs[i,valid,INDEX['level']]>0)&(obs[j,valid,INDEX['level']]>0)
            ok&=(obs[i,valid,INDEX['trades']]>0)&(obs[j,valid,INDEX['trades']]>0)
            idx=valid[ok]
            if not len(idx):continue
            diff=x[i,idx]-x[j,idx]
            path=np.sqrt((diff**2).mean(1))
            end=np.abs(diff[:,-1])
            narrow=(path<=CUTS['path'])&(end<=CUTS['end'])
            if not narrow.any():continue
            score=((np.log(v[ok])/np.log(CUTS['level']))**2+(np.log(n[ok])/np.log(CUTS['trades']))**2+
                    (path/CUTS['path'])**2+(end/CUTS['end'])**2)
            k=np.full(len(idx),i)
            items.append(np.column_stack([idx,k,np.full_like(k,j),score,v[ok],n[ok],path,end,long[ok]])[narrow])
    if not items:
        return np.empty((0,9))
    raw=np.vstack(items)
    order=np.lexsort((raw[:,2],raw[:,1],raw[:,3],raw[:,0]))
    used=np.zeros(r.shape,bool)
    result=[]
    for k in order:
        it,i,j=raw[k,:3].astype(int)
        if not (used[i,it] or used[j,it]):
            used[i,it]=True
            used[j,it]=True
            result.append(k)
    return raw[result]


def compute(period,calstage='cal',teststage='test'):
    cal=calibration(load_obs(period,calstage))
    d=load_obs(period,teststage)
    same=matched(d)
    idx=same[:,0].astype(int)
    ids=same[:,1:3].astype(int)
    take=lambda z:z[ids,idx[:,None]]
    words=take(d['codes'])
    hand=take(manual(d['obs']))
    predictions=predict(cal,words.reshape(-1,words.shape[-1]),hand.ravel()).reshape(len(idx),2,len(EVENTS),len(KINDS))
    fields=list(vocab(period).d['fields'])
    book=vocab(period).d['profile'][:,[fields.index(k) for k in PROFILE]]
    outputs=dict(t=d['t'][idx],clock_size=len(d['t']),tix=idx,a=ids,assets=d['assets'],codes=words[:,:,:9],raw=same,
                 p=predictions,y=take(d['y']),book=book[words[:,:,0]],manual=hand,dist=take(d['dist']))
    np.savez(OUT/f'{period}-comparison.npz',**outputs)
    print(period,len(idx),len(np.unique(idx)),flush=True)


def run():
    for p in ['blind',*PERIODS]:
        compute(p)
    np.save(OUT/'nov-candidates.npy',matched(load_obs('blind','last')))


if __name__=='__main__':
    run()
