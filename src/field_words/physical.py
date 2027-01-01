"""One set of causal features for local archived tapes and field/engine/market.blocks."""
import numpy as np

def archive(a):
    return np.column_stack([a[:,0],a[:,5],a[:,4],a[:,3],a[:,2],np.sqrt(a[:,1]),a[:,22],
                            a[:,7],np.rint(20*(1-a[:,28])),a[:,27]*np.maximum(a[:,4],1)])

def field(x):
    return x[:,[0,1,4,5,6,11,12,13,15,19]]

def extract(tape,idx,utc,unit,small=False):
    """units in bp; idx points at last observed 5-minute bucket. No history earlier than 24h."""
    assert min(idx)>=287
    ret,span,n,qty,flow,rv,peak,path,changes,burst=tape.T
    rv2=rv**2
    low=np.maximum(0,rv2-peak**2)
    def data(a,k):
        # Differencing at the right edge only. No padding required after 24h warmup.
        v=np.concatenate([[0.],np.cumsum(a,dtype=float)])
        return v[idx+1]-v[idx+1-k]
    price={}; ctx={}
    az=np.maximum(0,changes)
    for k in (3,12,36,72,144,288):
        price[f'v{k}']=np.sqrt(12/k*np.maximum(0,data(rv2,k)))
        price[f'rob{k}']=np.sqrt(12)/k*data(rv,k)
        if k not in (12,72,288):continue
        ss=np.maximum(0,data(rv2,k)); sd=np.sqrt(ss)
        jump=np.maximum(0,data(low,k))
        trades=data(n,k); nonzero=data(az,k)
        ticks=idx[:,None]-np.arange(k)
        price[f'nojump{k}']=np.sqrt(12/k*jump)
        price[f'peak{k}']=np.max(rv[ticks],axis=1)
        price[f'realrange{k}']=np.maximum(0,data(span,k))/k
        price[f'nonzero{k}']=data(path,k)/np.maximum(nonzero,1)
        price[f'rms{k}']=np.sqrt(ss/np.maximum(nonzero,1))
        ctx[f'activity{k}']=trades/k
        ctx[f'changes{k}']=nonzero/k
        ctx[f'nojump_ratio{k}']=jump/(ss+.01)
        ctx[f'efficiency{k}']=np.abs(data(ret,k))/(sd+.1)
        ctx[f'volume{k}']=data(qty,k)/k
        ctx[f'pathshape{k}']=data(path,k)/np.sqrt(ss*np.maximum(nonzero,1)+.01)
        ctx[f'zero_trades{k}']=data(n==0,k)/k
        ctx[f'impact{k}']=nonzero/(trades+1)
        ctx[f'burst{k}']=data(burst,k)/(trades+1)
        ctx[f'flow{k}']=data(np.abs(flow),k)/k
    hist=rv2[idx[:,None]-np.arange(287,-1,-1)].reshape(len(idx),24,12)
    hours=np.sqrt(hist.sum(2))
    for k in (6,24):
        for q in (.25,.5,.75):
            price[f'quantile_{k}_{q}']=np.quantile(hours[:,-k:],q,axis=1)
    for short,long in ((3,12),(12,72),(72,288)):
        ctx[f'pace{short}']=np.log((data(n,short)/short+1)/(data(n,long)/long+1))
        ctx[f'vol{short}']=np.log((price[f'v{short}']+.5)/(price[f'v{long}']+.5))
    ctx['hour_var']=np.std(np.log(hours+.5),axis=1)
    ctx['day_semivar']=np.std(np.log(hours[:,-6:]+.5),axis=1)
    phi=(utc%86400)*np.pi/43200
    ctx['weekend']=(utc//86400+3)%7>=5
    ctx['day']=np.sin(phi)
    ctx['night']=np.cos(phi)
    ctx['biday']=np.cos(phi*2)
    if small:
        price={k:price[k] for k in ('v3','v12','v36','v72','v144','v288','rob12','rob72','rob288',
                                    'peak12','peak72','nonzero12','nonzero72','nonzero288',
                                    'realrange12','realrange72','realrange288','quantile_6_0.5','quantile_24_0.5')}
        ctx={k:ctx[k] for k in ('activity12','activity72','activity288','changes12','changes72','changes288',
                                'nojump_ratio12','nojump_ratio72','efficiency12','volume12','volume288',
                                'pathshape72','flow72','pace12','pace72','vol12','vol72',
                                'hour_var','weekend','day','night')}
    return np.column_stack(list(price.values()))/unit,np.column_stack(list(ctx.values())),list(price),list(ctx)

def current(blocks,end,unit,small=True):
    rows=field(np.asarray(blocks[-288:],dtype=float))
    a,b,_,_=extract(rows,np.array([287]),np.array([end]),unit,small)
    return np.column_stack((a,b)).astype('f')
