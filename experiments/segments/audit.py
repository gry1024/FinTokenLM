"""Recalculate the registered scores from the per-asset probability records."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from protocol import ROOT,CAPACITIES,METHODS,digest
from run import GROUPS,TIMES


def paired_time_bounds(x,z,block,seed):
    # All assets are resampled together. Circular wrap keeps every time
    # equally represented and does not alter the original paired forecasts.
    rng=np.random.default_rng(seed)
    n=len(x)
    columns=(n+block-1)//block
    start=rng.integers(0,n,(10000,columns))
    length=np.minimum(block,n-block*np.arange(columns))
    def totals(v):
        cs=np.r_[0.,np.cumsum(np.tile(v,2))]
        return (cs[start+length]-cs[start]).sum(axis=1)
    gain=100*(1-totals(x)/totals(z))
    return np.quantile(gain,[.0125,.025,.975,.9875])


def metric(y,p):
    loss=(p-y)**2
    alert=p>=.2
    safe=p.clip(1e-12,1.-1e-12)
    return dict(n=int(y.size),outcomes=int(y.sum()),brier=float(loss.mean()),
                positive=float(loss[y].sum()/y.size),negative=float(loss[~y].sum()/y.size),
                log_loss=float(-np.where(y,np.log(safe),np.log1p(-safe)).mean()),
                probability=float(p.mean()),rate=float(y.mean()),
                alerts=int(alert.sum()),correct_alerts=int((alert&y).sum()),missed=int((~alert&y).sum()))


def compare(y,a,b,t,assets):
    x=(a-y)**2
    z=(b-y)**2
    time_x=x.mean(0)
    time_z=z.mean(0)
    by_asset=100*(1-x.mean(1)/z.mean(1))
    days=t//86400-t[0]//86400
    by_day=np.bincount(days,weights=time_z-time_x)
    leave=100*(1-(time_x.sum()-np.bincount(days,weights=time_x))/(time_z.sum()-np.bincount(days,weights=time_z)))
    result=dict(n=int(y.size),hours=len(t),test=float(x.mean()),control=float(z.mean()),
                gain=float(100*(1-x.mean()/z.mean())),delta=float(z.mean()-x.mean()),
                markets_better=int((by_asset>0).sum()),days_better=int((by_day>0).sum()),
                market_gains=dict(zip(assets,by_asset)),delete_day=[leave.min(),leave.max()])
    for block in (24,72,168):
        q=paired_time_bounds(time_x,time_z,block,996+block)
        result[str(block)]=q[1:3].tolist()
        if block==72:
            result['bonferroni_72']=[float(q[0]),float(q[3])]
    return result


def audit(z):
    assets=z['assets']
    t=z['t']
    assert np.array_equal(t,TIMES) and len(t)==694
    y=z['level']>1.
    out=dict(assets=list(assets),n=int(y.size),events=int(y.sum()),metrics={},comparisons={})
    for k in CAPACITIES:
        for name in METHODS:
            key=f'{name}_{k}'
            p=z[key]
            keep=t>=t[0]+86400 if name=='lag_variance' else np.ones(len(t),bool)
            assert np.isfinite(p[:,keep]).all() and (p[:,keep]>=0).all() and (p[:,keep]<=1).all()
            out['metrics'][key]=metric(y[:,keep],p[:,keep])
            if name!='variance':
                out['comparisons'][key]=compare(y[:,keep],z[f'variance_{k}'][:,keep],p[:,keep],t[keep],assets)
    return out


def summarize(folder):
    report={}
    for group in GROUPS:
        file=folder/(group+'.npz')
        if not file.exists():
            print(group,'no complete records')
            continue
        with np.load(file,allow_pickle=False) as z:
            out=audit(z)
        report[group]=out
        print(group,out['n'],out['events'])
        for k,r in out['comparisons'].items():
            print(k,round(r['test'],8),round(r['control'],8),round(r['gain'],4),
                  np.round(r['72'],4),r['markets_better'],r['days_better'])
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path,nargs='?',default=ROOT/'data/results')
    parser.add_argument('--write',action='store_true')
    opt=parser.parse_args()
    output=summarize(opt.folder)
    file=opt.folder/'metrics.json'
    if opt.write:
        file.write_text(json.dumps(output,indent=2))
    elif file.exists():
        previous=json.loads(file.read_text())
        for g,group in output.items():
            for k,m in group['comparisons'].items():
                saved=previous[g]['comparisons'][k]
                for name in ('gain','delta','test','control','24','72','168'):
                    np.testing.assert_allclose(m[name],saved[name],atol=1.e-10,rtol=1.e-10)
        print('Recalculated paired estimates agree.')
