"""Can archived vocabularies still recover the 32 IDs on the December page?"""
from observe import *
from alignment import maps,confusion,overlap
from describe import transforms,stats


def examples(stage,assets):
    block=load_obs('blind',stage)
    x=[]
    t=block['t']
    idx=[]
    for sym in assets:
        b,stamp,u=(development('blind',sym) if stage=='cal' else inputs('blind','client',sym))
        i=int(np.searchsorted(stamp,t[0]))
        sl=slice(i-79,i+len(t)+13)
        raw=prepare(b[sl],stamp[sl],u)[0][79:79+len(t)]
        x.append(raw)
        idx.append(int(np.flatnonzero(block['assets']==sym)[0]))
    w=block['codes'][idx,:,0]
    r=block['codes'][idx,:,1]
    return np.stack(x),w,r,block['obs'][idx]


def encode(lex,x):
    rows=[]
    for a in x:
        d=lex.d
        u=((a-d['xmean'])/d['xsd']).clip(-5.,5.)
        z=((project(u,d)-d['center'])*d['factor']).astype('f')
        rows.append(assign(z,d['book']).astype('u1'))
    return np.stack(rows)


def compare(w,label,x,sign,feat):
    mat=confusion(label,w)
    n=mat.sum(0)
    m=mat.sum(1)
    f1=overlap(mat).diagonal()
    average,_=stats(label.ravel(),x)
    recovered=np.take_along_axis(average,feat,axis=1)*sign>0
    valid=(n>=100)&(m>=100)
    return dict(total=int(mat.trace()),n=int(mat.sum()),agreement=mat.trace()/mat.sum(),
                known=n,pred=m,same=mat.diagonal(),f1=f1,primary=recovered[:,0],both=recovered.all(1),
                valid=valid)


def perform():
    anchor=vocab('blind')
    cal,cw,_,_=examples('cal',BASE)
    test,tw,r,obs=examples('test',NEW)
    shape=tw.shape
    source=json.loads((ROOT/'words.json').read_text())['words']
    feat=np.array([[HISTORY_NAMES.index(s['key']) for s in row['signature']] for row in source])
    sign=np.array([[s['sign'] for s in row['signature']] for row in source])
    x=transforms(obs.reshape(-1,len(NAMES)))
    x-=stats(r.ravel(),x)[0][r.ravel()]
    same=encode(anchor,test)
    assert np.array_equal(same,tw) and np.array_equal(encode(anchor,cal),cw)
    modes=('rank','center','overlap')
    rows=[]
    records=[]
    for period in PERIODS:
        reader=vocab(period)
        prev=encode(reader,cal)
        mapping,counts=maps(reader,anchor,np.stack([prev,cw],axis=-1))
        z=encode(reader,test)
        results={k:compare(tw,mapping[k][z],x,sign,feat) for k in modes}
        votes=np.argsort(-counts,axis=1,kind='stable')[:,:3]
        covered=(votes[z]==tw[...,None]).any(axis=2)
        hit=np.bincount(tw[covered],minlength=32)
        row=dict(period=period,top3=float(covered.mean()),**{k:float(v['agreement']) for k,v in results.items()})
        record=results['overlap']
        record.update(top3=hit,peer=np.argsort(mapping['overlap']))
        rows.append(row)
        records.append(record)
        print(period,row,flush=True)
    def merge(k):return np.stack([item[k] for item in records])
    n=merge('known')
    w=merge('same')
    valid=merge('valid')
    out=[]
    for j in range(32):
        a=valid[:,j]
        out.append(dict(id=j,n=int(n[0,j]),eligible=int(a.sum()),
            recovered=int(w[:,j].sum()),trials=int(n[:,j].sum()),
            recall=round(w[:,j].sum()/n[:,j].sum(),5),
            top3=round(merge('top3')[:,j].sum()/n[:,j].sum(),5),
            precision=round(w[:,j].sum()/max(1,merge('pred')[:,j].sum()),5),
            f1=round(float(merge('f1')[:,j].mean()),5),
            first=int(merge('primary')[a,j].sum()),both=int(merge('both')[a,j].sum()),
            byBook=merge('same')[:,j].tolist(),peers=merge('peer')[:,j].tolist()))
    summary={k:round(float(np.mean([r[k] for r in rows])),6) for k in [*modes,'top3']}
    summary.update(eligible=int(valid.sum()),first=int(merge('primary')[valid].sum()),
                   both=int(merge('both')[valid].sum()))
    result=dict(anchor='2026-09',alignAssets=BASE,alignRows=cw.size,testRows=tw.size,
                summary=summary,archive=rows,words=out)
    write(ROOT/'landmarks.json',result)
    print(summary,flush=True)


if __name__=='__main__':
    perform()
