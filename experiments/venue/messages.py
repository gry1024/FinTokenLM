"""Keep the local R+W prediction fixed when comparing remote payloads."""
from transfer import compare
from study.stats import paired
from venue_data import *


def assess(destination,origin):
    receiver=read('pred-'+destination)
    sender=read('pred-'+origin)
    base=receiver['r+w']
    y=receiver['actual']>1
    keep=receiver['valid']
    t=receiver['t']
    q={k:sender[k] for k in ('r','r+w','r+h','r+shape','r+vol','r+risk','r+manual','r+h+w')}
    q.update({'p5.'+k:np.rint(v*31)/31 for k,v in list(q.items())})
    q['id.w']=receiver['sent.r+w']
    q['id.vol']=receiver['sent.r+vol']
    q['id.shape']=receiver['sent.r+shape']
    # Decode remote words against the local R state, or decode a directly
    # transmitted probability. Only after decoding do the two votes mix.
    mix={k:(base+v)/2 for k,v in q.items()}
    mix['local']=base
    loss={k:np.where(keep,(v-y)**2,np.nan) for k,v in mix.items()}
    models={k:np.nanmean(v) for k,v in loss.items()}
    pairs={}
    for name,others in [('r+w',('local','r','r+h','r+shape','r+vol','r+risk','r+manual','p5.r+w')),
                        ('id.w',('local','id.vol','id.shape','p5.r+w','p5.r+h','p5.r+vol')),
                        ('p5.r+h',('local',)),
                        ('p5.r+w',('local','p5.r','p5.r+h','p5.r+shape','p5.r+vol','p5.r+risk'))]:
        for other in others:
            k=name+'/'+other
            z=compare(loss[name],loss[other],t)
            pairs[k]=z
            print(destination,k,round(z['percent'],3),np.round(z['blocks']['168']['percent'],3),z['wins'])
    return dict(models=models,pairs=pairs)


def liquidity():
    u=read('exchange',['unit'])['unit']
    v=read('local',['unit'])['unit']
    activity=read('same',['activity'])['activity'][:,::12].T
    thin=activity<.25
    sparse=np.broadcast_to(v[:,2]/u[:,2]<.25,thin.shape)
    z=read('pred-same')
    y=z['actual']>1.
    w=read('pred-exchange',['r+w'])['r+w']
    left=(z['r+w']-y)**2
    right=(z['r']-y)**2
    other=((z['r+w']+w)/2-y)**2
    out={}
    for k,mask in [('lowTrades',sparse),('normalTrades',~sparse),('thin',thin),('active',~thin)]:
        mask=mask&z['valid']
        def pair(a,b):
            q=paired(np.where(mask,a,np.nan),np.where(mask,b,np.nan),z['t'])
            return dict(gain=q['percent'],ci=q['blocks']['168']['percent'])
        out[k]=dict(n=int(mask.sum()),event=y[mask].mean(),assets=[s for s,ok in zip(SYMS,mask.any(0)) if ok],
                    word=pair(left,right),second=pair(other,left))
    return out


if __name__=='__main__':
    main=dict(bybit=assess('same','exchange'),binance=assess('exchange','same'),liquidity=liquidity())
    save(ROOT/'messages.json',main)
