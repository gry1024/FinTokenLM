"""Do the fixed September descriptions survive a change of trading venue?"""
from venue_data import *
from language.tape import rolling

REF=json.loads((ROOT/'reference.json').read_text())
HISTORY=('trades','cash','size','active','flow','body','jump','burst','pace','heat','chop','path','speed','short')


def historical(b,t,u,x,stamp):
    i=np.searchsorted(t,stamp)
    lo=i[0]-79
    sl=slice(lo,i[-1]+1)
    _,_,a,_=prepare(b[sl],t[sl],u)
    v,minute,r,n,f,j,q=a.astype('d').T
    i=i-lo
    h=i[:,None]+np.arange(-11,1)
    div=lambda x,y:np.divide(x,y,out=np.zeros_like(x),where=y>1.e-8)
    vol=np.linalg.norm(v[h],axis=1)
    count=n[h].mean(1)
    cash=q[h].mean(1)
    size=div(cash,count)
    active=x[:,59]
    flow=div((q[h]*f[h]).sum(1),12*cash)
    body=div(r[h].sum(1),vol)
    peak=div(j[h].max(1),vol)**2
    burst=div(n[h].max(1),12*count)
    pace=(n[h[:,-3:]].mean(1)+.1)/(n[h[:,:9]].mean(1)+.1)
    heat=(np.linalg.norm(v[h[:,-3:]],axis=1)/np.sqrt(3)+.1)/(np.linalg.norm(v[h[:,:9]],axis=1)/3+.1)
    chop=div(np.linalg.norm(minute[h],axis=1),vol)
    path=div(np.abs(r[h]).sum(1),vol*np.sqrt(12))
    speed=(vol+.1)/(np.sqrt(np.maximum(rolling(v*v,72)[i],0)/6)+.1)
    short=div(v[i]**2,vol**2)
    z=np.column_stack((np.log(.1+count),np.log(.1+cash),np.log(.1+size),active,flow,
          np.arcsinh(body),peak,burst,np.log(pace),np.log(heat),chop,path,np.log(speed),short))
    return z,12*count*u[2],12*cash*u[1],r[h].sum(1)*u[0],vol*u[0]


def means(label,x):
    n=np.bincount(label,minlength=32)
    return np.stack([np.bincount(label,weights=y,minlength=32)
                     for y in x.T],axis=1)/n[:,None].clip(min=1),n


def signs(q):
    code=q['w']
    r=q['r']
    valid=q['valid']
    x=q['hist']
    labels=np.array([[HISTORY.index(tag) for tag,_ in row['labels']] for row in REF])
    true=np.array([[sign for _,sign in row['labels']] for row in REF])
    def study(rows,days=None):
        y=x[rows]
        ix=r[rows]
        w=code[rows]
        y-=means(ix,y)[0][ix]
        sd=y.std(axis=0).clip(.02)
        m,n=means(w,y/sd)
        v=np.take_along_axis(m,labels,axis=1)
        ok=n>=100
        if days is not None:
            uniq=np.array([len(np.unique(days[w==j])) for j in range(32)])
            ok=(n>=20)&(uniq>=3)
        return dict(effect=v,n=n,valid=ok,same=(v*true)>0)
    total=study(valid)
    local=[]
    for j in range(len(SYMS)):
        rows=valid.copy()
        rows[np.arange(len(SYMS))!=j]=False
        local.append(study(rows,q['t'][rows[j]]//86400))
    total['marketValid']=np.stack([z['valid'] for z in local])
    total['marketSame']=np.stack([z['same'] for z in local])
    return total


def summary(hit,mask):
    return dict(n=int(mask.sum()),first=int(hit[...,0][mask].sum()),
                both=int(hit.all(axis=-1)[mask].sum()))


def compare(a,b):
    eligible=a['valid']&b['valid']
    shared=a['marketValid']&b['marketValid']
    return dict(binance=summary(a['same'],eligible),bybit=summary(b['same'],eligible),
                agree=summary(a['same']==b['same'],eligible),
                bothMatchReference=summary(a['same']&b['same'],eligible),
                markets=dict(binance=summary(a['marketSame'],shared),
                         bybit=summary(b['marketSame'],shared),
                         agree=summary(a['marketSame']==b['marketSame'],shared),
                         bothMatchReference=summary(a['marketSame']&b['marketSame'],shared)))


def describe(route):
    q=read(route,['t','x','w','r','unit','valid'])
    hist=[]
    info=[]
    for j,asset in enumerate(SYMS):
        if route=='exchange':
            b,t,_=series(asset,'blind')
        else:
            with np.load(DIR/f'{asset}-12.npz') as z:
                b,t=z['b'],z['t']
        x,count,cash,net,vol=historical(b,t,q['unit'][j],q['x'][j],q['t'])
        hist.append(x)
        info.append(dict(trades=count,quote=cash,net=net,vol=vol,active=x[:,3]))
    q['hist']=np.stack(hist)
    current=signs(q)
    n=current['n']
    pi=n[n>0]/n.sum()
    value=dict(first=summary(current['same'],current['valid']),
               markets=summary(current['marketSame'],current['marketValid']),
               n=n,columns=current['effect'],effective=float(np.exp(-np.sum(pi*np.log(pi)))))
    return q,current,value,group(info)


def run():
    out={}
    b,bn,ref,x=describe('exchange')
    out['exchange']=ref
    for scheme in ROUTES[1:]:
        a,pairs,stats,y=describe(scheme)
        stats['paired']=compare(bn,pairs)
        z=a['valid']
        def medians(info):
            return {k:np.nanmedian(np.where(z,v,np.nan),axis=1) for k,v in info.items()}
        corr=lambda k:[np.corrcoef(v[i],w[i])[0,1] for v,w,i in
             [(xx,yy,ok) for xx,yy,ok in zip(x[k],y[k],z)]]
        matched=(a['w']==b['w'])
        counts=np.bincount(a['w'][z&matched],minlength=32)
        denom=stats['n']+ref['n']
        f1=[float(2*c/d) if d else None for c,d in zip(counts,denom)]
        stats.update(same=counts,f1=f1,
                     agreement=float(matched[z].mean()))
        if scheme=='same':
            stats.update(venue=medians(y),binance=medians(x),
                         correlation={k:corr(k) for k in ('net','vol','trades','active')})
        out[scheme]=stats
        print(scheme,stats['effective'],stats['agreement'],stats['paired'],flush=True)
    save(ROOT/'interpretation.json',dict(assets=SYMS,rows=int(b['valid'].sum()),summary=out))


if __name__=='__main__':
    run()
