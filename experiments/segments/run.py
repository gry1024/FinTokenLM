"""Offline December evaluation, using local closed 15s cells only."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from protocol import (BASE,NEW,ROOT,CACHE,utc,units,measures,targets,encode,features,
                      weights,predict,digest,CAPACITIES,METHODS,decode)

BEGIN=utc('2026-12-01')
FIRST=utc('2026-12-02T01:00:00')
LAST=utc('2026-12-30T22:00:00')
TIMES=np.arange(FIRST,LAST+1,3600)
GROUPS={'new':NEW,'base':BASE}


def paths(asset):
    return [CACHE/'market'/f'{asset}-2026-12-{day:02d}-cells.npz' for day in range(1,31)]


def material(asset):
    if asset not in NEW+BASE:
        raise ValueError(asset)
    raw=np.empty((len(paths(asset))*5760,4))
    unit=units(asset)
    source=sha256(unit.astype('<f8').tobytes())
    for day,path in enumerate(paths(asset)):
        with np.load(path,allow_pickle=False) as z:
            g=z['g']
        k=day*5760
        if g.shape!=(5760,8) or not np.array_equal(g[:,0],BEGIN//15+k+np.arange(5760)):
            raise ValueError('not an aligned 15s tape: '+str(path))
        raw[k:k+5760]=g[:,4:8]
        source.update(g.astype('<f8').tobytes())
    if not np.isfinite(raw).all() or (raw[:,0]<=0).any():
        raise ValueError(asset)
    x=measures(raw,unit)
    packets=encode(x,unit)
    outcome=targets(x,(TIMES-BEGIN)//15)
    return packets,outcome,source.hexdigest()


def evaluate(group,models):
    lookup=GROUPS[group]
    missing={a:[p.name for p in paths(a) if not p.is_file()] for a in lookup}
    missing={k:v for k,v in missing.items() if v}
    assets=[a for a in lookup if a not in missing]
    rows=[]
    levels=[]
    audit={}
    for asset in assets:
        z,level,token=material(asset)
        rows.append(z)
        levels.append(level)
        audit[asset]=token
    if not rows:
        return {},dict(missing=missing,sources=audit)
    f=(TIMES-BEGIN)//1200-1
    records=dict(t=TIMES,assets=np.asarray(assets),level=np.asarray(levels),
                 duration=np.stack([decode(z['variance'],'variance')[1][f] for z in rows]).astype('u1'))
    for kind in METHODS:
        valid=(TIMES>=FIRST+86400) if kind=='lag_variance' else np.ones(len(TIMES),bool)
        x=np.vstack([features(z,kind,f[valid],TIMES[valid]) for z in rows])
        if not np.isfinite(x).all():
            raise ValueError('missing observation')
        for leaves in CAPACITIES:
            name=f'{kind}_{leaves}'
            p=np.full(records['level'].shape,np.nan)
            p[:,valid]=predict(models[name],x).reshape(len(rows),-1)
            records[name]=p
    return records,dict(missing=missing,sources=audit)


def run(destination):
    destination.mkdir(parents=True,exist_ok=True)
    models=weights()
    log={'model_sha256':digest(ROOT/'weights.npz')}
    for group in GROUPS:
        records,source=evaluate(group,models)
        log[group]=source
        if records:
            np.savez_compressed(destination/f'{group}.npz',**records)
        print(group,'assets',len(source['sources']),'missing',list(source['missing']),flush=True)
    (destination/'sources.json').write_text(json.dumps(log,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'recomputed')
    run(parser.parse_args().out)
