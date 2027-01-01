"""CPU recipe. The final allowed origin is November 30, 22:00 UTC. All fits end in October."""
from pathlib import Path
import os
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import json
import sys
import gc
import resource
import numpy as np
import lightgbm as lgb
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
if __package__:
    from .physical import field,extract
else:
    from physical import field,extract

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'weights'
BASE=ROOT.parent
sys.path.insert(0,str(BASE))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(BASE) / _sub)) if (Path(BASE) / _sub).is_dir() else None
from engine.market import SOURCE,BASE as WATCH,CACHE,utc,GATE
from engine.codec import GRID

def date(day):
    return utc('2026-'+day)

SEP,OCT,NOV,STOP=[date(s) for s in ('09-01','10-01','11-01','12-01')]
ORIGIN=np.concatenate([np.arange(SEP,OCT-3899,1200),np.arange(OCT,NOV-3899,1200),np.arange(NOV,STOP-3899,3600)])
TR=ORIGIN<NOV
VA=~TR
CORE=np.isin(SOURCE,WATCH)
D=75
F=33
SEEDS=(31,76,197,205,412,613)
SPEC=dict(objective='binary',learning_rate=.06,num_leaves=15,max_depth=5,min_data_in_leaf=360,
          lambda_l2=14.,lambda_l1=.2,max_bin=63,feature_fraction=.80,bagging_fraction=.85,
          bagging_freq=1,num_threads=2,deterministic=True,force_col_wise=True,verbosity=-1,
          metric='None',histogram_pool_size=40)
REG={**SPEC,'objective':'regression','learning_rate':.05,'num_leaves':12,
     'min_data_in_leaf':165,'lambda_l2':9.,'lambda_l1':.05,'feature_fraction':.75,'bagging_fraction':.75}

def message(*s):
    print(*s,'peak',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),'MiB',flush=True)

def build():
    # Read only the 63 source slices. A slice has a complete, fixed August--November clock.
    assert len(SOURCE)==63 and CORE.sum()==16
    x=np.empty((len(ORIGIN),len(SOURCE),D),dtype='f')
    outcomes=np.empty((len(ORIGIN),len(SOURCE)))
    units={}
    for j,sym in enumerate(SOURCE):
        with np.load(CACHE/'slices'/f'{sym}.npz') as f:
            t=f['t']
            np.testing.assert_array_equal(t,np.arange(date('08-01')+300,STOP+1,300))
            b=f['b']
            unit=json.loads(str(f['description']))['scale']
        ix=np.searchsorted(t,ORIGIN)
        np.testing.assert_array_equal(t[ix],ORIGIN)
        np.testing.assert_array_equal(t[ix+13],ORIGIN+3900)
        units[sym]=unit
        p,c,price,ctx=extract(field(b),ix,ORIGIN,float(unit[0]))
        x[:,j]=np.column_stack((p,c))
        outcomes[:,j]=np.linalg.norm(b[ix[:,None]+np.arange(2,14),11],axis=1)/unit[0]
    assert np.isfinite(x).all() and np.isfinite(outcomes).all()
    schema={'anchor_ix':[price.index(k) for k in ('v3','v12','v36','v72','quantile_24_0.5')],
            'names':price+ctx+['log_anchor','log_sigma','forecast_adjustment'],
            'log_ix':[j for j,k in enumerate(price+ctx) if k.startswith(('activity','changes','volume','impact'))],
            'unit':units,'nbooks':len(SEEDS),'gate':GATE,'grid':GRID.tolist(),
            'train_rows':int(TR.sum()*len(SOURCE)),'validation_rows':int(VA.sum()*len(SOURCE))}
    message('source',x.shape)
    return x,outcomes,schema

def direct(x,y):
    targets=y[TR].ravel()
    hours=np.repeat(ORIGIN[TR]%3600==0,len(SOURCE))
    for seed in (537,144):
        tr=x[TR].reshape(-1,D)
        r=np.random.default_rng(seed)
        f=np.where(hours,1.,np.exp(r.uniform(-.55,.55,len(targets))))
        tr[:,:F]/=f[:,None]
        model=lgb.train({**SPEC,'seed':seed},lgb.Dataset(tr,label=targets>f*GATE),num_boost_round=105)
        model.save_model(str(DEST/f'direct_{seed}.txt'))
        del tr,model;gc.collect()
        message('direct',seed)

def context(x,schema):
    levels=np.maximum(x[:,:,schema['anchor_ix']].astype(float),.04)
    a=np.prod(levels**[.1,.35,.25,.15,.15],axis=2)
    h=np.empty((*x.shape[:2],D+3),dtype='f')
    h[:,:,:D]=x
    h[:,:,:F]=np.log(np.maximum((x[:,:,:F]+.1)/a[:,:,None],.001))
    for j in schema['log_ix']:
        h[:,:,j]=np.log1p(np.maximum(0,h[:,:,j]))
    h[:,:,D]=np.log(a)
    h[:,:,D+1:]=0
    return a,h

def estimate(h,target,train,test,tag=None):
    d=D+1
    xx=h[train,:,:d].reshape(-1,d)
    yy=target[train].ravel()
    z=h[test,:,:d].reshape(-1,d)
    out=[]
    for seed in (915,732):
        model=lgb.train({**REG,'seed':seed},lgb.Dataset(xx,label=yy),num_boost_round=100)
        if tag:model.save_model(str(DEST/f'{tag}_{seed}.txt'))
        out.append(model.predict(z,num_threads=2))
        del model;gc.collect()
    message('regression',tag,len(xx))
    return np.mean(out,axis=0).reshape(test.sum(),len(SOURCE))

def error_laws(x,y,schema):
    a,h=context(x,schema)
    delta=np.log((y+.1)/(a+.1))
    sept=ORIGIN<OCT
    octo=TR & ~sept
    mid=sept & (ORIGIN>=(SEP+15*86400))
    early=ORIGIN<(SEP+15*86400)-3900
    scale_fit=mid & (ORIGIN<(SEP+22*86400)-3900)
    word_fit=mid & (ORIGIN>=(SEP+22*86400))
    assert not np.any(ORIGIN[octo]+3900>=NOV)
    adjustment=np.zeros_like(delta)
    for tr,va,tag in ((early,mid,None),(sept,octo,None),(TR,VA,'location')):
        adjustment[va]=estimate(h,delta,tr,va,tag)
    err=delta-adjustment
    sigma=np.ones_like(err)
    valid=word_fit|(~sept)
    sigma[valid]=np.maximum(.08,estimate(h,np.abs(err).clip(0,1.5),scale_fit,valid,'scale'))
    h[:,:,D+1]=np.log(sigma)
    h[:,:,D+2]=adjustment
    r=err/sigma
    train=h[word_fit].reshape(-1,D+3)
    calibrate=h[octo].reshape(-1,D+3)
    residual=r[octo].ravel()
    order=np.argsort(residual)
    target=r[word_fit].ravel()[:,None]
    labels=np.column_stack([target>np.array([-1.5,-.8,-.4,0,.4,.8,1.4,2.,3.]),
                            target.clip(-2,2)*.35,np.abs(target).clip(0,2)*.35])
    meta={'residual':residual[order],'sd':train.std(0)}
    for j,seed in enumerate(SEEDS):
        word=DecisionTreeRegressor(max_leaf_nodes=24,max_depth=8,max_features=.47,
                                   min_samples_leaf=350,random_state=seed).fit(train,labels)
        tr=word.tree_
        leaves=np.flatnonzero(tr.children_left<0)
        codes=np.searchsorted(leaves,word.apply(calibrate))
        meta['class'+str(j)]=codes[order].astype('u1')
        for field_,val in (('feat',tr.feature),('left',tr.children_left),('right',tr.children_right)):
            meta[field_+str(j)]=val.astype('int16')
        meta['cut'+str(j)]=tr.threshold
        message('dictionary',j,len(leaves))
    np.savez_compressed(DEST/'laws.npz',**meta)
    schema.update(split_rows={k:int(v.sum()*len(SOURCE)) for k,v in (
        ('scale',scale_fit),('tree',word_fit),('calibration',octo))})
    (DEST/'schema.json').write_text(json.dumps(schema,indent=2),encoding='utf8')

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    x,y,schema=build()
    if 'resume' not in sys.argv:direct(x,y)
    error_laws(x,y,schema)
    np.savez_compressed(CACHE/'fields'/'validation63.npz',x=x[VA][:,CORE],y=y[VA][:,CORE],
                        names=np.asarray(SOURCE)[CORE],clock=ORIGIN[VA])
    message('complete')

if __name__=='__main__':
    with threadpool_limits(2):main()
