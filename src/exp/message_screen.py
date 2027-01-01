"""Break down direction, synchronization and market-wide scale using only the sender history."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from exp.broad import *
from scipy.special import expit
from threadpoolctl import threadpool_limits
def show(label,run,d):
    sign=np.mean(d)
    p=shift(run.p,(run.tev+d)[:,None])
    e=run.err-(p-run.event)**2
    byday=np.array([x.mean()/run.err.mean()*100 for x in np.array_split(e,6)])
    a=run.gain(d)
    print(f"{label:24} {a[0]:+.3f} {a[1]:+.3f} {a[2]:.0f} {a[3]:+.3f}  sd={d.std():.3f}  5d={np.round(byday,1)}",flush=True)

def groups(cols):
    by=lambda names:[i for i,q in enumerate(cols) if q in names]
    suffix=lambda key,horizons:by([key+str(k) for k in horizons])
    tags=lambda keys:[i for i,q in enumerate(cols) if any(k in q for k in keys)]
    presets={}
    short=[1,3,12]
    full=short+[72,288]
    for k in full:
        for v in ['asymsign','asymreturn']:
            presets[f'{v}{k}']=suffix(v,[k])
    presets["down"]=suffix('asymsign',short)
    presets["ret"]=suffix('asymreturn',short)
    presets["sign+size"]=tags(['asymsign','asymreturn'])
    presets["abs_direction"]=tags(['syncsign','syncreturn'])
    presets["signed+abs4"]=tags(['asymsign','asymreturn','syncsign','syncreturn'])
    presets["shape"]=tags(['_slope','_agreement','std_trend'])
    presets["signed+vol"]=presets["sign+size"]+suffix("med_v",full)
    presets["compact"]=presets["signed+abs4"]+suffix("std_trend",full)+suffix("med_agreement",full)+suffix("mean_slope",[3,12,72,288])
    presets["pvol"]=presets["compact"]+suffix("med_v",full)
    return presets

def test_run(run):
    for label,ix in groups(run.names).items():
        alpha=1./3 if len(ix)>1 else .05
        b=regress(run.X[:,ix],run.r,len(run.X)*alpha)
        d=(run.V[:,ix]-run.X[:,ix].mean(0))@b
        show(label,run,d)
    for mode in ['direction','direction vol slope']:
        d=run.ridge(mode,.5)
        for val in (.7,1.,1.3,1.6,1.9):
            show(mode+str(val),run,d*val)
        q=run.ridge(mode,.5,((run.data['y'][run.mask][:,run.fit]>1.)-run.data['p'][run.mask][:,run.fit]).mean(1)*10)
        show('direct'+mode,run,q)
if __name__=="__main__":
    with threadpool_limits(2):
        a=prep()
        for src in ('sender','client'):
            print(src,flush=True)
            test_run(Run(a,src))

