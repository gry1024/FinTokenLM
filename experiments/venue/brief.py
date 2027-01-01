"""Condensed paired counts and source attribution for a browser reading."""
from venue_data import *
from engine.market import SOURCE


def read_json(stem):
    return json.loads((ROOT/(stem+'.json')).read_text())


def headline(z):
    return dict(gain=z['percent'],abs=z['absolute'],ci=z['blocks']['168']['percent'],
                assets=z['wins'],withoutOne=z['loo'],holm=z.get('holm'))


def signature():
    reference=read_json('reference')
    inputs=read_json('interpretation')['summary']
    result=[dict(id=row['id'],title=row['title'],f1=inputs['same']['f1'][row['id']])
            for row in reference]
    for k,name in [('exchange','binance'),('same','bybit')]:
        d=read(k,['x','w','valid','actual'])
        before=np.exp(d['x'][:,:,51].astype('d'))-.06
        after=d['actual']*GATE/np.sqrt(12)
        for item in result:
            code=item['id']
            mask=d['valid']&(d['w']==code)
            n=int(mask.sum())
            item[name]=dict(n=n,alarm=int((d['actual'][mask]>1).sum()),
                     amp=int((((after+.1)/(before+.1))[mask]>1.3).sum()),
                     active=float(np.median(d['x'][:,:,59][mask])) if n else None)
    return result


def lag_profile():
    left=read('exchange',['w','valid'])
    right=read('same',['w','valid'])
    prior=np.arange(24,left['w'].shape[1]-24)
    out=[]
    for shift in (-24,-12,-6,-3,-1,0,1,3,6,12,24):
        ix=prior+shift
        ok=left['valid'][:,prior]&right['valid'][:,ix]
        same=left['w'][:,prior]==right['w'][:,ix]
        out.append(dict(minutes=shift*5,n=int(ok.sum()),rate=float(same[ok].mean())))
    return out


def summarize():
    assert not set(SYMS)&set(SOURCE)
    sem=read_json('interpretation')
    q=sem['summary']['same']
    x=read_json('analogs')['same']['w']
    p=read_json('transfer')['summary']
    a=read_json('sequence')['same']
    m=read_json('messages')
    z=m['bybit']
    signals=read_json('masking')
    r=p['same']
    prices=q['correlation']
    transfers=['r+w/r','r+w/r+shape','r+w/r+vol','r+w/r+manual','r+w/r+risk','r+w/r+h',
               'r+h+w/r+h','sent.r+w/r','sent.r+w/r+w','half.r+w/r+w']
    names=['r','r+w','r+shape','r+vol','r+risk','r+manual','r+h','r+h+w','sent.r+w','half.r+w']
    costs=['local','r+w','r+h','id.w','p5.r+w','p5.r+h','id.vol']
    subset=['w.ipd','w.bag','w.shuffle','w.tuples','shape.slope','vol.slope']
    data=dict(start=START,last=END-3900,assets=SYMS,valid=r['n'],events=r['positive'],rows=sem['rows'],
              overlap=q['agreement'],sameCount=int(sum(q['same'])),directions=q['paired'],
              words=signature(),lag=lag_profile(),
              market=[dict(asset=s,tradeBinance=q['binance']['trades'][j],tradeBybit=q['venue']['trades'][j],
                 activeBinance=q['binance']['active'][j],activeBybit=q['venue']['active'][j],
                 returnCorr=prices['net'][j],volCorr=prices['vol'][j],
                 wordGain=r['pairs']['r+w/r']['perMarket'][j]) for j,s in enumerate(SYMS)],
              controls={k:{n:v for n,v in row.items() if n!='perMarket'} for k,row in x.items()},
              reverse=read_json('analogs')['reverse']['w']['fixedPrice'],
              transfers={k:headline(r['pairs'][k]) for k in transfers},
              brier={k:r['models'][k]['brier'] for k in names},
              activity=weights(p),localSyntax={k:headline(a['pairs'][k]) for k in subset},
              priceOnly={k:headline(s['pairs']['r+w.full/r+w.price']) for k,s in signals.items()},
              costs={k:z['models'][k] for k in costs},
              benefits={k:headline(z['pairs'][k]) for k in ('r+w/local','p5.r+w/local','p5.r+h/local','id.w/local',
                             'id.w/p5.r+w','p5.r+w/p5.r+h','r+w/r+h')},
              liquidity=m['liquidity'])
    return data


def weights(p):
    return {k:dict(w=entry['models']['r+w']['brier'],
            gain=headline(entry['pairs']['r+w/r']),second=headline(entry['pairs']['half.r+w/r+w']))
            for k,entry in p.items()}


def rounded(x):
    if isinstance(x,dict):return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [rounded(y) for y in x]
    if isinstance(x,float):return round(x,7)
    return x


if __name__=='__main__':
    data=rounded(summarize())
    (ROOT/'brief.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    print(data['lag'])
    for code in (0,3,15,17,27,31):print(data['words'][code])
    print('same',data['sameCount'],data['rows'])
