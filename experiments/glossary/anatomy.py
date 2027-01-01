"""Do differences come from the cross-sectional mean, or who gets the alarm?

This is a second-stage diagnostic on already observed data. Models and
calibration lookups are identical to the matching analysis.
"""
from twins import KINDS,calibration,predict,manual
from observe import *
from compare import bootstrap,ci,safe_ratio


def error_terms(pred,y):
    # Input: time, client, method. Orthogonal Brier decomposition.
    err=pred-y[:,:,None]
    joint=err.mean(axis=1)**2
    all_loss=(err*err).mean(axis=1)
    return np.stack([all_loss,joint,all_loss-joint],axis=-1)


def score_period(period):
    cal=calibration(load_obs(period,'cal'))
    x=load_obs(period,'test')
    keep=x['t']%3600==0
    ids=x['codes'][:,keep]
    count,n,_=ids.shape
    prob=predict(cal,ids.reshape(-1,ids.shape[-1]),manual(x['obs'][:,keep]).ravel())
    p=prob.reshape(count,n,len(EVENTS),len(KINDS)).transpose(1,0,2,3)
    y=x['y'][:,keep].transpose(1,0,2)
    # Total, shared error and dispersion per exchange hour.
    return np.stack([error_terms(p[:,:,j,:],y[:,:,j]) for j in range(len(EVENTS))],axis=1)


def full(months):
    values=[score_period(m) for m in months]
    summary=np.vstack(values)
    design=dict(month=np.repeat(np.arange(len(months)),[len(v) for v in values]),
                tix=np.concatenate([12*np.arange(len(v)) for v in values]))
    draw=bootstrap(design,[12*len(v) for v in values])
    results={}
    for k,name in enumerate(EVENTS):
        rows=summary[:,k]
        tab=rows.mean(axis=0)
        base=tab[0,0]
        delta=rows[:,0]-rows[:,1]
        denom=draw(rows[:,0,0])
        intervals=[ci(100*safe_ratio(draw(z),denom)) for z in delta.T]
        results[name]=dict(r=tab[0].tolist(),rw=tab[1].tolist(),point=(100*delta.mean(0)/base).tolist(),
                           ci=intervals)
    return results


def matched_terms(months):
    output={}
    rows=[]
    sizes=[]
    idx=[]
    for month in months:
        with np.load(OUT/(month+'-comparison.npz')) as z:
            p,y=z['p'],z['y']
            rows.append(np.stack([error_terms(p[:,:,j,:],y[:,:,j]) for j in range(len(EVENTS))],axis=1))
            sizes.append(int(z['clock_size']))
            idx.append(z['tix'])
    design=dict(month=np.repeat(np.arange(len(months)),[len(v) for v in idx]),tix=np.concatenate(idx))
    draw=bootstrap(design,sizes)
    summary=np.vstack(rows)
    for k,name in enumerate(EVENTS):
        values=summary[:,k]
        r,w=values[:,0,:],values[:,1,:]
        denom=draw(r[:,0])
        gain=r-w
        interval=[ci(100*safe_ratio(draw(z),denom)) for z in gain.T]
        # Unique conditional-information test. Remove pair mean and compare
        # the residuals to the best ex post diagonal coefficient (diagnostic).
        mean=r[:,0].mean()
        output[name]=dict(r=r.mean(0).tolist(),rw=w.mean(0).tolist(),point=(100*gain.mean(0)/mean).tolist(),
                          ci=interval)
    return output


if __name__=='__main__':
    results={}
    for name,months in (('dec',['blind']),('annual',PERIODS)):
        entry={'matched':matched_terms(months),'allHour':full(months)}
        results[name]=entry
        for sample in entry:
            print(name,sample,flush=True)
            for y,s in entry[sample].items():
                print(y,np.round(s['point'],3),np.round(s['ci'][2],3),flush=True)
        write(ROOT/'anatomy.json',results)
