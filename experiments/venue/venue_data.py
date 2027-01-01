"""Reconstruct the original paired 11 spot markets without any download."""
from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIELD = next(p for ancestor in ROOT.parents for p in (ancestor,ancestor/'field')
             if (p/'language'/'lexicon.py').is_file())
sys.path.insert(0, str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
from context.learn import vocab, load, interval, producers, development
from context.levels import hourly_y
from engine.market import GATE, utc
from engine.fields import series
from grammar.conditional_table import issue
from language.tape import prepare, elementary
from study.venues import units, SYMBOLS, DIR
from study.stats import write as save

OUT = ROOT/'cache'
OUT.mkdir(exist_ok=True)
SYMS = tuple(SYMBOLS)
START = utc('2026-12-02T01:00')
END = utc('2026-12-30T22:00')+3900
ROUTES = ('exchange','same','activity','local')
Q = {'speed':8,'short':4,'activity':32}
CATEGORICAL = ('w','shape','vol','ratio','risk','manual','r')


def valid(bad, ix, history=72):
    """Include the closing price before the first full historical block."""
    s=np.r_[0,np.cumsum(bad,dtype='i8')]
    return (ix>=history)&(s[ix+14]==s[np.maximum(ix-history,0)])


def cells(raw,lo,hi,lex,spec,detail):
    """Full 5-min sweep plus a 55-min prefix for 12-token histories."""
    b,t,u=raw
    d=issue(raw,lo-3300,hi,300,lex,spec)
    j=np.searchsorted(t,d['t'])
    ix=j[11:]
    assert t[ix[0]]==lo and t[ix[-1]]+3900==hi
    cols=b[j]
    c=elementary(cols[:,11]/u[0],cols[:,0]/u[0],cols[:,4]/u[2],cols[:,12]/u[0])
    sub=slice(ix[0]-79,ix[-1]+14)
    loc=ix-ix[0]+79
    x,_,a,_=prepare(b[sub],t[sub],u)
    y=hourly_y(a,loc)
    assert np.array_equal(d['y'][11:],y>1)
    result={k:d[k][11:] for k in (*CATEGORICAL,*Q)}
    result['future']=y
    a2=np.arange(0,len(ix),4 if not detail else 12)
    history=a2[:,None]+np.arange(12)
    for name in ('w','shape','vol'):
        result['seq_'+name]=d[name][history]
    for k,name in enumerate('ipd'):
        result['seq_'+name]=c[history,k]
    if detail:
        result['x']=x[loc]
        result['ix']=ix
    return result


def group(r):
    return {k:np.stack([v[k] for v in r]) for k in r[0]}


def training(lex,spec):
    lo=interval('blind',-2)
    hi=interval('blind',0)
    if not (OUT/'train.npz').exists():
        bundle=group([cells(development('blind',s),lo,hi,lex,spec,False)
                      for s in producers('blind')])
        np.savez(OUT/'train.npz',**bundle)
    print('training',lo,hi,flush=True)


def observed(lex,spec):
    clock5=np.arange(START,END-3899,300)
    result={k:[] for k in ROUTES}
    coverage={}
    for s in SYMS:
        b,t,u=series(s,'blind')
        with np.load(DIR/f'{s}-12.npz') as z:
            a,stamp,bad=z['b'],z['t'],z['bad']
            checks=json.loads(str(z['meta']))['minute_check']
        own=units(s)
        support={}
        for key,raw in [('exchange',(b,t,u)), ('same',(a,stamp,u)),
                        ('activity',(a,stamp,np.r_[u[0],own[1:]])),('local',(a,stamp,own))]:
            entry=cells(raw,START,END,lex,spec,True)
            idx=entry.pop('ix')
            assert np.array_equal(raw[1][idx],clock5)
            mask=valid(bad,np.searchsorted(stamp,clock5))
            entry['valid']=mask
            entry['unit']=raw[2]
            entry['actual']=np.linalg.norm(raw[0][idx[:,None]+np.arange(2,14),11],axis=1)/u[0]/GATE
            result[key].append(entry)
            support[key]=int(mask[::12].sum())
        coverage[s]=dict(reference=u,local=own,valid=support,badBlocks=int(bad.sum()),audit=checks)
        print(s,support,flush=True)
    for k,entries in result.items():
        np.savez(OUT/f'{k}.npz',t=clock5,**group(entries))
    save(ROOT/'coverage.json',coverage)


def read(name,fields=None):
    with np.load(OUT/f'{name}.npz') as z:
        return {k:z[k] for k in z.files if fields is None or k in fields}


if __name__=='__main__':
    import resource
    lex,spec=vocab('blind'),load('blind')
    training(lex,spec)
    observed(lex,spec)
    print('peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
