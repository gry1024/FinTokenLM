"""Fixed September–October training. Only this script needs LightGBM."""
from __future__ import annotations
import argparse
import gc
import json
import os
import resource
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import lightgbm as lgb
from protocol import BASE,METHODS,CAPACITIES,ROOT,HOME,encode,measures,features,predict,units,utc,targets

PARAM=dict(objective='binary',metric='binary_logloss',num_threads=1,min_data_in_leaf=128,
           learning_rate=.055,lambda_l2=4.,max_bin=127,feature_fraction=1.,bagging_fraction=1.,
           seed=128,deterministic=True,force_col_wise=True,verbosity=-1)
ROUNDS=160
BEGIN=utc('2026-09-01')
END=utc('2026-11-01')


def archive(asset):
    """Fill sparse 15s grids. Empty sells and buys stay zero, only close carries."""
    if asset not in BASE:
        raise ValueError(asset)
    cells=np.zeros(((END-BEGIN)//15,4))
    for month in ('09','10'):
        raw=np.fromfile(HOME/f'{asset}USDT-trades-2026-{month}.bin',dtype='<f8').reshape(-1,14)
        index=raw[:,0].astype('i8')-BEGIN//15
        if index[0]<0 or index[-1]>=len(cells) or np.any(raw[:,12]):
            raise ValueError('unexpected source grid')
        cells[index]=raw[:,4:8]
        if month=='09' and index[0]>0:
            cells[0,0]=raw[0,1]
    loc=np.maximum.accumulate(np.where(cells[:,0]>0,np.arange(len(cells)),0))
    cells[:,0]=cells[loc,0]
    return cells


def flatten(model,leaves):
    shape=(ROUNDS,2*leaves-1)
    field=np.full(shape,-1,dtype='i2')
    threshold=np.zeros(shape)
    left=np.zeros(shape,dtype='i2')
    right=np.zeros(shape,dtype='i2')
    trees=model.dump_model()['tree_info']
    assert len(trees)==ROUNDS
    for i,tree in enumerate(trees):
        counter=iter(range(shape[1]))
        def put(node):
            j=next(counter)
            if 'leaf_value' in node:
                threshold[i,j]=node['leaf_value']
            else:
                assert node['decision_type']=='<='
                field[i,j]=node['split_feature']
                threshold[i,j]=node['threshold']
                left[i,j]=put(node['left_child'])
                right[i,j]=put(node['right_child'])
            return j
        put(tree['tree_structure'])
    return field,threshold,left,right


def train(destination):
    destination.mkdir(exist_ok=True,parents=True)
    t=np.arange(BEGIN+26*3600,END-3900+1,1200)
    idx=(t-BEGIN)//15
    frame=(idx//80)-1
    data=[]
    labels=[]
    for asset in BASE:
        unit=units(asset)
        x=measures(archive(asset),unit)
        data.append(encode(x,unit))
        labels.append(targets(x,idx)>1.)
        del x
    y=np.concatenate(labels)
    export={}
    errors={}
    for kind in METHODS:
        X=np.vstack([features(z,kind,frame,t) for z in data])
        assert X.shape==(len(y),91) and np.isfinite(X).all()
        ds=lgb.Dataset(X,label=y,free_raw_data=True)
        for leaves in CAPACITIES:
            model=lgb.train({**PARAM,'num_leaves':leaves},ds,num_boost_round=ROUNDS)
            name=f'{kind}_{leaves}'
            arrays=flatten(model,leaves)
            check=X[::101]
            errors[name]=float(np.max(abs(model.predict(check,num_threads=1)-predict(arrays,check))))
            if errors[name]>1e-12:
                raise ArithmeticError(name)
            export.update({name+'_'+key:value for key,value in zip('vblr',arrays)})
            print(name,'peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
        del ds,model,X
        gc.collect()
    np.savez_compressed(destination/'weights.npz',**export)
    provenance=dict(train_symbols=BASE,first=int(t[0]),last=int(t[-1]),last_outcome=int(t[-1]+3900),
                   timestamps=len(t),observations=len(y),events=int(y.sum()),parameters=PARAM,
                   rounds=ROUNDS,capacities=CAPACITIES,lightgbm=lgb.__version__,numpy=np.__version__,
                   export_error=errors)
    (destination/'training.json').write_text(json.dumps(provenance,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=ROOT/'rebuilt')
    train(cli.parse_args().out)
