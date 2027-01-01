"""What does W recover within a time, R, H and conventional descriptions?"""
from observe import *
from conditional_table import fit, predict
from evidence import table_input
from describe import tags
from compare import bootstrap, ci, safe_ratio

METHODS=('r+h+w','r+h+shape','r+h+vol','r+h+manual','r+h+w.centered')


def decompose(p,y,parent,group=0,selected=None):
    # This is an evaluation-only decomposition, not a deployable predictor.
    g=np.broadcast_to(group,y.shape)
    if selected is None:
        selected=np.ones_like(y,dtype=bool)
    asset,t=np.where(selected)
    code=t.astype('i8')*2048*1024+g[asset,t]
    _,label,count=np.unique(code,return_inverse=True,return_counts=True)
    useful=count[label]>=2
    a,b=asset[useful],t[useful]
    k=label[useful]
    z=y[a,b].astype(float)
    def pooled(x):
        return np.bincount(k,weights=x,minlength=len(count))[k]/count[k]
    def aggregate(x):
        return np.bincount(b,weights=x,minlength=y.shape[1])
    z0=pooled(z)
    e=parent[a,b]-z
    base=e*e
    actual=aggregate(z)
    eligible=aggregate(np.ones_like(z))
    grouped=aggregate(1.0/count[k])
    outcomes=aggregate((z!=z0).astype(float))
    rows=[eligible,grouped,actual,outcomes,aggregate(base)]
    for method in METHODS:
        x=p[method][a,b]
        d=base-(x-z)**2
        # Hyper-specific prediction gain over giving everybody in the group
        # the same mean of its individual forecasts. Parent is constant here.
        center=pooled(x)
        binary=aggregate((abs(center-x)>1.e-10).astype(float))
        individual=(center-z)**2-(x-z)**2
        # Exact expected Brier reduction vs random shuffling of the same
        # group forecast multiset. Not the independent-ID placebo.
        covariance=2*(x-center)*(z-z0)
        rows.extend([binary,aggregate(d),aggregate(individual),aggregate(covariance)])
    return np.stack(rows,axis=1)


def all_rows(p,y,mask):
    base=(y-p['r+h'])**2
    z=[mask.sum(0),(mask*y).sum(0),(mask*base).sum(0)]
    for k in METHODS:z.append((mask*(base-(y-p[k])**2)).sum(0))
    return np.stack(z,axis=1)


def run_fold(period):
    train=load_obs(period,'cal')
    model=fit(table_input(train))
    del train
    test=load_obs(period,'test')
    d=table_input(test)
    d['t']=np.broadcast_to(d['t'],d['r'].shape)
    q=predict(d,model)
    p=q['p']
    y=q['y']
    z=q['codes']
    ts=test['t']
    mask=ts%3600==0
    known=tags(test['obs'].reshape(-1,len(NAMES))).astype('i8')
    which=(known@(1<<np.arange(known.shape[1]))).reshape(y.shape)
    state=32*z['r'].astype('i8')+z['h']
    all_same=2048*state+which
    group={'state':decompose(p,y,p['r+h'],state),'exact':decompose(p,y,p['r+h'],all_same)}
    group['unmarked']=all_rows(p,y,mask[None,:]&(which==0))
    group['marked']=all_rows(p,y,mask[None,:]&(which!=0))
    group['hour']=all_rows(p,y,np.broadcast_to(mask,y.shape))
    print(period,group['exact'][:,0].sum(),flush=True)
    return group


def summarize(periods):
    items=[run_fold(period) for period in periods]
    sizes=[len(v['hour']) for v in items]
    d={'month':np.repeat(np.arange(len(items)),sizes),'tix':np.concatenate([np.arange(n) for n in sizes])}
    draw=bootstrap(d,sizes)
    result={}
    for label in items[0]:
        v=np.vstack([k[label] for k in items])
        grouped=label in ('state','exact')
        parent=v[:,4 if grouped else 2]
        b=draw(parent)
        def report(delta):
            return dict(gain=100*delta.sum()/parent.sum(),interval=ci(100*safe_ratio(draw(delta),b)))
        n=v[:,0].sum()
        summary=dict(n=int(n),timestamps=int((v[:,0]>0).sum()),observed=v[:,2 if grouped else 1].sum()/n,
                     base=parent.sum()/n)
        if grouped:
            summary.update(groups=round(v[:,1].sum()),mixedLabels=int(v[:,3].sum()))
        models={}
        for j,name in enumerate(METHODS):
            if grouped:
                changed,total,individual,covariance=v[:,5+4*j:9+4*j].T
                models[name]=dict(total=report(total),individual=report(individual),
                                  vsPermuted=report(covariance),changed=int(changed.sum()))
            else:
                models[name]=dict(total=report(v[:,3+j]))
        result[label]=dict(summary=summary,models=models)
        print(label,summary,models[METHODS[0]],flush=True)
    return result


if __name__=='__main__':
    z={}
    for key,months in [('dec',['blind']),('annual',PERIODS)]:
        z[key]=summarize(months)
        write(ROOT/'residuals.json',z)
