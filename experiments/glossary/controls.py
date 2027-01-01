"""Post-hoc checks for persistent activity and market identity confounding."""
from twins import *
from compare import merge,bootstrap,separate,readout


def within(data):
    # One market, same UTC 5-min slot, same weekday/weekend category.
    # Pick the closest unused preceding day at each time. Only past
    # observations enter selection. Do not choose the sign of a difference.
    t=data['t']
    weekend=(t//86400+3)%7>=5
    r=data['codes'][:,:,1]
    z=data['obs']
    obs=data['path']
    candidates=[]
    for lag in range(288,len(t),288):
        i,j=np.where((r[:,lag:]==r[:,:-lag])&(weekend[lag:]==weekend[:-lag]))
        h=j+lag
        def gap(k):
            x=z[i,j,INDEX[k]].astype('d'); y=z[i,h,INDEX[k]].astype('d')
            return np.where(np.minimum(x,y)>0,np.maximum(x,y)/np.maximum(1.e-10,np.minimum(x,y)),np.inf)
        level=gap('level')
        trades=gap('trades')
        ok=(level<=1.1)&(trades<=1.25)
        if not ok.any():continue
        i,j,h,level,trades=[v[ok] for v in (i,j,h,level,trades)]
        path=obs[i,j]-obs[i,h]
        dist=np.sqrt((path*path).mean(1)); end=np.abs(path[:,-1])
        keep=(dist<=.4)&(end<=.3)
        score=(np.log(level)/np.log(1.10))**2+(np.log(trades)/np.log(1.25))**2+(dist/.4)**2+(end/.3)**2
        if keep.any():candidates.append(np.column_stack([i,j,h,score])[keep])
    candidate=np.vstack(candidates)
    order=np.lexsort((candidate[:,1],candidate[:,3],candidate[:,2]))
    used=np.zeros(r.shape,bool)
    take=[]
    for k in order:
        i,j,h=candidate[k,:3].astype(int)
        if not used[i,j] and not used[i,h]:
            used[i,j]=used[i,h]=True
            take.append(k)
    i,j,h=candidate[take,:3].astype(int).T
    return np.column_stack([i,i]),np.column_stack([j,h])


def enrich(period):
    cal=calibration(load_obs(period,'cal'))
    d=load_obs(period,'test')
    i,j=within(d)
    codes=d['codes'][i,j]
    p=predict(cal,codes.reshape(-1,codes.shape[-1]),manual(d['obs'][i,j]).ravel())
    p=p.reshape(len(i),2,len(EVENTS),len(KINDS))
    same=dict(p=p,y=d['y'][i,j],w=codes[:,:,0],obs=d['obs'][i,j],id=i[:,0])
    with np.load(OUT/f'{period}-comparison.npz') as f:
        hourly=d['obs'][f['a'],f['tix'][:,None]]
    np.savez(OUT/f'{period}-extra.npz',hourly=hourly,**same)
    print(period,len(i),flush=True)


def contrasts(x,endpoint):
    ix=EVENTS.index(endpoint)
    p=x['p'][:,:,ix,1]
    y=x['y'][:,:,ix].astype(float)
    direction=np.sign(p[:,0]-p[:,1])
    use=direction!=0
    if not use.any():return {'n':0}
    margin=((y[:,0]-y[:,1])*direction)[use]
    pred=np.abs(p[:,0]-p[:,1])[use]
    k=((p-y)**2).mean(1)[use]
    flat=((p.mean(1)[:,None]-y)**2).mean(1)[use]
    return dict(n=len(pred),gap=margin.mean(),forecast_gap=pred.mean(),brier_saved=(flat-k).mean(),
                wins=int((margin>0).sum()),losses=int((margin<0).sum()))


def study(periods):
    d,sizes=merge(periods)
    per=[]
    obs=[]
    for p in periods:
        with np.load(OUT/f'{p}-extra.npz') as z:
            per.append(dict(p=z['p'],y=z['y'],w=z['w'],id=z['id']))
            obs.append(z['hourly'])
    same={k:np.concatenate([x[k] for x in per]) for k in per[0]}
    current=np.concatenate(obs)
    draw=bootstrap(d,sizes)
    def close(k,tol):
        return np.abs(current[:,0,INDEX[k]]-current[:,1,INDEX[k]])<=tol
    r_n=d['codes'][:,0,3]==d['codes'][:,1,3]
    a=close('active',.10)
    f=close('flow',.10)
    j=close('jump',.10)&close('burst',.10)
    masks=dict(active=a,flow=f,activityLevel=r_n,activeFlow=a&f,rnActive=r_n&a,activeFlowConcentration=a&f&j,
               sameHuman=d['manual'][:,0]==d['manual'][:,1])
    out={'within_total':len(same['p'])}
    for target in ('risk','amp','count','buy','jump'):
        extra=contrasts(same,target)
        month=[contrasts(x,target) for x in per]
        byAsset=[contrasts({k:x[same['id']==i] for k,x in same.items()},target) for i in range(16)]
        args=dict(within=extra,months=month,markets=byAsset)
        print(target,'within',extra['n'],round(extra['gap']*100,3),sum(x.get('gap',0)>0 for x in month),
              sum(x.get('gap',0)>0 for x in byAsset),flush=True)
        for k,mask in masks.items():
            outcome=separate(d,draw,target,mask=mask)
            args[k]=outcome
        print('same time stricter',[(k,args[k]['n'],round(args[k].get('delta',0)*100,3)) for k in masks],flush=True)
        out[target]=args
    return out


if __name__=='__main__':
    for p in ['blind',*PERIODS]:
        enrich(p)
    report=dict(dec=study(['blind']),annual=study(PERIODS))
    write(ROOT/'controls.json',report)
