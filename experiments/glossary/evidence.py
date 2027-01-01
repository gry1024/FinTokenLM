"""A compact browser payload. Example selectors receive no realized labels."""
from words import *
from conditional_table import fit as fit_tables, predict as predict_tables


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def pick(raw, active, ids):
    # Two illustrative rules specified after the aggregate mechanisms were
    # known. Scan UTC in order and return both hits AND misses unchanged.
    match=(raw[:,4]<1.05)&(raw[:,5]<1.10)&(raw[:,6]<.15)&(raw[:,7]<.15)
    allow=match&(ids[:,0]!=ids[:,1])
    gap=np.abs(active[:,0]-active[:,1])
    found={}
    for key,mask in [('different',gap>=.40),('similar',gap<=.05)]:
        idx=np.flatnonzero(allow&mask)
        found[key]=(len(idx),int(idx[0]))
    return found


def table_input(d):
    c=d['codes']
    values={k:d['obs'][:,:,INDEX[k]] for k in ('speed','short','heat','pace')}
    from twins import manual
    return dict(t=d['t'],y=d['y'][:,:,-1],w=c[:,:,0],r=c[:,:,1],shape=c[:,:,2],
                vol=c[:,:,5],ratio=c[:,:,4],manual=manual(d['obs']),
                activity=d['obs'][:,:,INDEX['active']],**values)


def examples():
    with np.load(OUT/'blind-comparison.npz') as z:
        raw, ids, asset, j=z['raw'],z['codes'][:,:,0],z['a'],z['tix']
    with np.load(OUT/'blind-extra.npz') as z:
        active=z['hourly'][:,:,INDEX['active']]
    picked=pick(raw, active, ids)
    lex=vocab('blind')
    spec=load('blind')
    d=load_obs('blind','cal')
    cal=calibration(d)
    model=fit_tables(table_input(d))
    del d
    test=load_obs('blind','test')
    q=predict_tables(table_input(test), model)
    out={}
    for key,(n,k) in picked.items():
        pos=j[k]
        t=int(test['t'][pos])
        a,b=asset[k]
        match=dict(zip(('hourRatio','activityRatio','pathRms','endGap','sixHourRatio'),rounded(raw[k,4:])))
        def get(i):
            item=detail(lex,spec,'dec',str(test['assets'][i]),t,cal)
            item['observed']={name:rnd(test['obs'][i,pos,INDEX[name]]) for name in LABELS}
            item['path']=rounded(test['path'][i,pos])
            item['h']=int(q['codes']['h'][i,pos])
            item['tables']={name:dict(p=rnd(q['p'][name][i,pos],6),n=int(q['n'][name][i,pos]))
                            for name in ['r','r+w','r+h','r+h+w','r+h+shape','r+h+vol']}
            return item
        out[key]=dict(t=t,n=n,match=match,a=get(a),b=get(b))
    return out


def calendar():
    a=read('annual')
    b=read('portability')
    rows=[]
    for v,d in zip(a['periods'][1:],b['rows'][1:]):
        assert v['period']==d['period']
        rows.append(dict(period=v['period'],n=v['n'],**{k:m['agreement'] for k,m in v['methods'].items()},
                         top3=rnd(d['retrieval']['3']/d['n']),chance=v['methods']['overlap']['chance']))
    return dict(anchor=a['anchor'],n=a['n'],summary=a['summary'],rows=rows,own=b['own'],
                anchored=b['anchor'],topK=b['topK'])


def matching(key):
    m=read('matched')[key]
    g=read('controls')[key]
    d=read('anatomy')[key]
    h=read('hand')[key]
    def take(r):
        return {k:r[k] for k in ('n','delta','high','low','interval','expected') if k in r}
    events={}
    for event in ('buy','jump','risk','amp','count'):
        ctrl=g[event]
        base=m['tasks'][event]
        events[event]=dict(all=take(base['separation']),active=take(ctrl['active']),
                           activeFlow=take(ctrl['activeFlow']),within=ctrl['within'])
    return dict(summary=m['summary'],events=events,tagged=h['tag_n'],total=h['total'],
                decomposition={k:s['risk'] for k,s in d.items()})


def tables(key):
    m=read('portable')[key]
    models={k:v for k,v in m['models'].items()
            if k in ('r','r+w','r+h','r+h1','r+h2','r+h+w','r+h+shape','r+h+vol','r+h+risk',
                     'r+h+w.centered','r+h+manual','r+h+shuffle')}
    losses={k:{f:v[f] for f in ('brier','empty','large')} for k,v in models.items()}
    diffs={}
    for base in models:
        if base=='r+h+w':continue
        v=m['results']['r+h+w/'+base]
        diffs[base]=dict(gain=v['relative'],ci=v['interval']['7'],months=v['months'],assets=v['assets'])
    return dict(rows=m['rows'],months=len(m['months']),frequency=m['observed'],models=losses,vs=diffs)


def compact(d):
    if isinstance(d,dict):return {k:compact(v) for k,v in d.items()}
    if isinstance(d,list):return [compact(v) for v in d]
    if isinstance(d,float):return round(d,7)
    return d


if __name__=='__main__':
    cards=read('words')
    payload=dict(checks=cards['checks'],renewal=calendar(),fields=cards['fields'],examples=examples(),
                 matching={k:matching(k) for k in ('annual','dec')},
                 tables={k:tables(k) for k in ('annual','dec')})
    write(ROOT/'evidence.json',compact(payload))
