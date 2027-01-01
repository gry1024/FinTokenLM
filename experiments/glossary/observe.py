"""History-only glossary records. All fitted readers come from field."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
FIELD=next(p for parent in ROOT.parents for p in [parent, parent/'field'] if (p/'language'/'lexicon.py').is_file())
sys.path.insert(0,str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
from engine.market import BASE,SOURCE,NEW,utc,iso,GATE
from engine.relay import CLIENTS
from engine.codec import assign
from language.lexicon import project
from language.tape import prepare,rolling
from context.learn import load,vocab,interval,development
from context.levels import infer,hourly_y
from study.evidence import inputs,definition
from exp.window import PERIODS

OUT=ROOT/'cache'
OUT.mkdir(exist_ok=True)
NAMES=('level','trades','cash','size','active','flow','body','jump','burst','pace','heat','chop','up','down','path','speed','short','long')
HISTORY_NAMES=('trades','cash','size','active','flow','body','jump','burst','pace','heat','chop','path','speed','short')
INDEX={k:i for i,k in enumerate(NAMES)}
EVENTS=('amp','count','up','buy','jump','risk')
PROFILE=('amplitude12>1.3','count12>1.75','body12>0','flow12>0.3','jump12>0.5')
def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
def codes(lex,x):
    d=lex.d
    a=((x-d['xmean'])/d['xsd']).clip(-5.,5.)
    z=((project(a,d)-d['center'])*d['factor']).astype('f')
    w=assign(z,d['book']).astype('u1')
    delta=np.sqrt(np.mean((z-d['book'][w])**2,axis=1))
    return w,delta,assign(a,d['shape']).astype('u1')
def reduced(lex,spec,b,t,u,ix,ref=None):
    start=ix[0]-79
    stop=ix[-1]+14
    b=b[start:stop]
    t=t[start:stop]
    ix=ix-start
    x,_,a,c=prepare(b,t,u)
    v,minute,r,n,f,j,q=a.astype(float).T
    x=x[ix]
    w,distance,shape=codes(lex,x)
    R=infer(spec['past'],x)[0]
    raw=x[:,48:].astype(float)
    h=ix[:,None]+np.arange(-11,1)
    vol=np.linalg.norm(v[h],axis=1)
    hv=rolling(v*v,72)[ix]
    v6=np.sqrt(np.maximum(hv,0)/6)
    count=n[h].mean(1)
    money=q[h].mean(1)
    ratio=lambda x,y:np.divide(x,y,out=np.zeros_like(x),where=y>1.e-8)
    size=ratio(money,count)
    active=raw[:,11]
    flow=ratio((f[h]*q[h]).sum(1),12*money)
    body=ratio(r[h].sum(1),vol)
    jump=ratio(j[h].max(1),vol)**2
    burst=ratio(n[h].max(1),12*count)
    pace=(n[h[:,-3:]].mean(1)+.1)/(n[h[:,:9]].mean(1)+.1)
    heat=(np.linalg.norm(v[h[:,-3:]],axis=1)/np.sqrt(3)+.1)/(np.linalg.norm(v[h[:,:9]],axis=1)/3+.1)
    chop=ratio(np.linalg.norm(minute[h],axis=1),vol)
    first=ratio(r[h[:,:6]].sum(1),np.linalg.norm(v[h[:,:6]],axis=1))
    last=ratio(r[h[:,6:]].sum(1),np.linalg.norm(v[h[:,6:]],axis=1))
    path=ratio(np.abs(r[h]).sum(1),vol*np.sqrt(12))
    speed=(vol+.1)/(v6+.1)
    short=ratio(v[ix]**2,vol**2)
    obs=np.column_stack([vol/GATE,count,money,size,active,flow,body,jump,burst,pace,heat,chop,first,last,path,speed,short,v6/GATE])
    shape_path=(np.cumsum(r[h],axis=1)/np.maximum(vol[:,None],1.e-7)).clip(-10,10).astype('f')
    future=ix[:,None]+np.arange(2,14)
    fv=np.linalg.norm(v[future],axis=1)
    amp=(fv/np.sqrt(12)+.1)/(vol/np.sqrt(12)+.1)
    acceleration=(n[future].mean(1)+.2)/(count+.2)
    ret=r[future].sum(1)
    buy=(f[future]*q[future]).sum(1)/(q[future].sum(1)+.1)
    peak=j[future].max(1)/(fv+.1)
    y=np.column_stack([amp>1.3,acceleration>1.75,ret>0,buy>.3,peak>.5,hourly_y(a,ix)>1]).astype('u1')
    cols=[w,R,shape,np.searchsorted(spec['cuts']['n'],x[:,48].astype(float)),infer(spec['ratio'],x)[0],infer(spec['vol'],x)[0],*c[ix].T]
    if ref is not None:
        cols.append(codes(ref,x)[0])
    return dict(obs=obs.astype('f'),path=shape_path,y=y,dist=distance.astype('f'),codes=np.column_stack(cols).astype('u1'))
def make(period,stage,assets,lex,spec,ref=None):
    filename=OUT/f'{period}-{stage}.npz'
    if filename.exists():return
    if stage=='test':
        _,start,end=definition(period,'client')
        last=utc('2026-12-30T22:00') if period=='blind' else end-3900
    else:
        gap={'train':-3,'first':-2,'last':-1,'cal':-2}[stage]
        start=interval(period,gap)
        last=interval(period,0 if stage=='cal' else gap+1)-3900
    times=np.arange(start,last+1,300)
    store={}
    for k,asset in enumerate(assets):
        b,ts,u=inputs(period,'client',asset) if stage=='test' else development(period,asset)
        ix=np.searchsorted(ts,times)
        assert np.array_equal(ts[ix],times)
        data=reduced(lex,spec,b,ts,u,ix,ref)
        for name,z in data.items():
            if name not in store:
                store[name]=np.empty((len(assets),*z.shape),dtype=z.dtype)
            store[name][k]=z
    np.savez(filename,t=times,assets=np.asarray(assets),**store)
    print(period,stage,len(assets),len(times),flush=True)
def load_obs(period,stage):
    with np.load(OUT/f'{period}-{stage}.npz') as z:
        return dict(z)
def run(period):
    lex=vocab(period)
    spec=load(period)
    if period=='blind':
        for stage in ('train','first','last','cal'):
            make(period,stage,SOURCE,lex,spec)
        make(period,'test',NEW,lex,spec)
    else:
        ref=vocab(PERIODS[0])
        make(period,'cal',BASE,lex,spec,ref)
        make(period,'test',CLIENTS,lex,spec,ref)
if __name__=='__main__':
    import resource
    for period in (['blind'] if sys.argv[-1]=='current' else PERIODS):
        run(period)
        print('RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
