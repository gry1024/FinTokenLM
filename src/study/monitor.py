"""Reconcile independent live forecasts at their original cutoffs.

A late or unissued prediction is never reconstructed. Only the realized labels
may be recovered from published price data after the window has closed.
"""
from __future__ import annotations
from pathlib import Path
from argparse import ArgumentParser
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import ROOT,GATE,iso
from engine.feed import arrays
from engine.prospect import read,results,receipts,digest
from engine.codec import AT,GRID,twcrps,quantile
from study.stats import write,operative,top

MAIN=['word','trade','candle','har','simple','error_direct','error_global','error_words','error_control','error_mix','error_soft']
PAIRED=['community','independent','trade','candle','har','exact','silence','utc','independent_equal',
      'mean_clock','scalar','level','direction','common_hour','declines','quick','scrambled',
      'scalar_continuous','level_continuous','direction_continuous','common_hour_continuous',
      'declines_continuous','quick_continuous','scrambled_continuous']
WORDS=['word','base','raw','raw_word','candle','shape','soft']
REVISION=['trade','revision','unbinned']
NAMES={'main':MAIN,'pair':PAIRED,'sequence':WORDS+['word_ar_prob','base_ar_prob'],'revision':REVISION}

def locations(root,task):
    folder=Path(root)/('pair' if task=='pair' else 'live')
    local=folder/('language' if task=='sequence' else 'r8' if task=='revision' else '.')
    return folder,local

def records(root,task):
    folder,local=locations(root,task)
    cfg=read(folder/'spec.json')
    if task=='sequence':cfg.update(read(local/'spec.json'))
    tt=np.arange(cfg['first'],cfg['last']+1,300)
    if task=='revision':
        calls=[read(p) for p in sorted(local.glob('[0-9]*.json'))]
    else:calls=receipts(local)
    done=results(folder)
    valid={c['origin']:c for c in calls if c['valid']}
    return tt,valid,done

def row(root,task,t):
    folder,local=locations(root,task)
    item=arrays(folder/'pred'/f'{t}.npz')
    if task=='revision':item.update(arrays(local/f'{t}.npz'))
    elif task=='sequence':
        ck=local/'pred'/f'{t}.npz'
        with np.load(ck) as z:
            item.update({k:z[k] for k in WORDS+['word_ar_prob','base_ar_prob','word_ar_up','base_ar_up','context']})
    return item

def summaries(batch,names,observed):
    if not len(batch):return {}
    y=np.stack(observed)
    out=dict(crossings=int((y>1).sum()),count=int(y.size),trials=len(batch),scores={})
    for name in names:
        z=np.stack([item[name] for item in batch])
        p=z[...,AT] if z.ndim==3 else z
        r=p if name!='simple' else np.stack([a['ratio'] for a in batch])
        sub=dict(brier=float(((p.astype('d')-(y>1))**2).mean()),p=float(p.mean()),
                 top2=int(top(r,y).sum()),count_rmse=float(np.sqrt(((p.sum(1)-(y>1).sum(1))**2).mean())))
        if z.ndim==3:
            z=z.reshape(-1,len(GRID))
            sub['tail']=float(twcrps(z,y.ravel()).mean())
            sub['crps']=float(twcrps(z,y.ravel(),0.).mean())
            sub['p90_over']=int((y.ravel()>quantile(z,.9)).sum())
        for th,effect in [('10',1.),('20',.5)]:
            oper=operative(p,y,10.,effect)
            sub[th]={k:float(v.sum()) for k,v in oper.items()}
        out['scores'][name]=sub
    return out

def ledger(root,task,out=None):
    times,calls,done=records(root,task)
    assets=[];issued=[];settled=[];anchor=[]
    values=[];observed=[];data=[]
    names=NAMES[task]
    latency=[]
    for t in times:
        if t not in calls:continue
        x=row(root,task,t)
        c=calls[t]
        lag=c['issued_ms']/1000-t
        issued.append(int(t));latency.append(lag)
        mature=t in done
        if mature:
            actual=done[t]
            y=np.asarray(actual['rv'])/(GATE*x['units'])
            values.append(x);observed.append(y);settled.append(int(t));anchor.append(t%3600==0)
        assets=x['assets']
        for j,s in enumerate(assets):
            book=dict(time=int(t),utc=iso(t),issued_ms=c['issued_ms'],settled_ms=actual['asof_ms'] if mature else '',
                       asset=s,hour=int(t%3600==0),gate_bp=float(GATE*x['units'][j]),rv_bp=actual['rv'][j] if mature else '',
                       outcome=int(y[j]>1.) if mature else '')
            if task=='pair':book['id']=int(x['message'][-1])
            if task=='sequence':
                book['id']=int(x['context'][j,-1,3])
                book.update({name:float(x[name][j]) for name in ('word_ar_up','base_ar_up')})
            if task=='main':book['id']=int(x['word_ids'][j,-1])
            if task=='revision':book['id']=int(x['revision_ids'][j,-1])
            for name in names:
                a=x[name]
                book[name]=float(a[j,AT] if a.ndim==2 else a[j])
            data.append(book)
    hh=[j for j,k in enumerate(anchor) if k]
    folder,local=locations(root,task)
    summary=dict(first=int(times[0]),last=int(times[-1]),planned=len(times),hourly_plan=int((times%3600==0).sum()),
                 issued=len(issued),settled=len(settled),valid_hours=sum(t%3600==0 for t in issued),
                 mature_hours=len(hh),assets=list(assets),version=digest(local/'spec.json'),
                 lags=np.quantile(latency,[0,.5,.95,1]) if latency else None,
                 unavailable=[iso(t) for t in times if issued and t<=max(issued) and t not in calls],
                 hourly=summaries([values[j] for j in hh],names,[observed[j] for j in hh]),
                 all=summaries(values,names,observed))
    if out:
        write(out/(task+'.json'),summary)
        if data:
            with (out/(task+'.csv')).open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    return summary

def inspect(root,task,t):
    x=row(root,task,t)
    _,calls,done=records(root,task)
    if t not in calls:raise ValueError("no timely forecast")
    print(task,iso(t),'UTC','issued +%.2fs'%(calls[t]['issued_ms']/1000-t))
    if t in done:r=np.asarray(done[t]['rv'])
    else:r=np.full(len(x['assets']),np.nan)
    hurdle=x['units']*GATE
    for j,name in enumerate(x['assets']):
        p={k:round(float(x[k][j,AT] if x[k].ndim==2 else x[k][j]),4) for k in NAMES[task][:6]}
        print(name,round(float(hurdle[j]),2),round(float(r[j]),2),round(float(r[j]/hurdle[j]),3),p)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('tasks',nargs='*')
    p.add_argument('--out',type=Path)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--inspect',type=int)
    a=p.parse_args()
    for task in a.tasks or NAMES:
        if a.inspect is not None:inspect(a.root,task,a.inspect);continue
        z=ledger(a.root,task,a.out)
        print(task,z['issued'],'issued,',z['settled'],'mature,',z['mature_hours'],'disjoint hours',flush=True)
        if z['hourly']:
            print('crossings',z['hourly']['crossings'],'/',z['hourly']['count'])
            for k,v in z['hourly']['scores'].items():
                print('%-20s %.7f %3d'%(k,v['brier'],v['top2']))

