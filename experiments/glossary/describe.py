"""Describe September words using only their historical observations."""
from observe import *
from functools import lru_cache

STAGES={'sep':'train','oct':'first','nov':'last','dec':'test'}
LABELS=dict(level='小时波动 / 警戒线',trades='相对成交笔数',cash='相对成交额',size='相对笔均成交额',
       active='成交活跃格占比',flow='主动净买额占比',body='净位移 / 小时波动',jump='最大单跳方差占比',
       burst='最忙五分钟笔数占比',pace='后15分钟相对笔数比',heat='后15分钟相对波动比',chop='分钟与15秒波动比',
       path='五分钟累计路程比',speed='近一小时与六小时波动比',short='末五分钟方差占比')
TAG_LABELS={
  'advance':'一小时明显上行','decline':'一小时明显下行','reversal':'前后半小时反向',
  'volume_up':'波动与成交同步放大','diverge':'波动与成交背离','cool':'波动与成交同步降温',
  'active_buy':'主动买盘偏多','active_sell':'主动卖盘偏多','sparse':'交易稀疏',
  'single_jump':'单跳贡献突出','rush':'成交集中在五分钟'}
FAMILY={'trades':'scale','cash':'scale','size':'scale','body':'direction','flow':'direction',
        'active':'continuity','path':'continuity','chop':'continuity','jump':'peak','burst':'peak',
        'pace':'pace','heat':'pace','short':'pace','speed':'pace'}
def tags(obs):
    get=lambda a:obs[:,INDEX[a]]
    body=get('body'); up=get('up'); down=get('down')
    h=get('heat'); v=get('pace')
    return np.column_stack([body>=1,body<=-1,(up*down<0)&(abs(up)>=.7)&(abs(down)>=.7),
        (h>=1.3)&(v>=1.3),((h>=1.3)&(v<=.8))|((h<=.8)&(v>=1.3)),(h<=.8)&(v<=.8),
        get('flow')>=.3,get('flow')<=-.3,get('active')<.25,get('jump')>=.25,get('burst')>=.4])

def transforms(obs):
    x=obs[:,[INDEX[k] for k in HISTORY_NAMES]].astype('f')
    for j,k in enumerate(HISTORY_NAMES):
        if k in ('trades','cash','size'):
            x[:,j]=np.log(.1+x[:,j])
        elif k in ('pace','heat','speed'):
            x[:,j]=np.log(x[:,j])
        elif k=='body':
            x[:,j]=np.arcsinh(x[:,j])
    return x

def stats(w,x):
    n=np.bincount(w,minlength=32)
    total=np.column_stack([np.bincount(w,weights=v,minlength=32) for v in x.T])
    return total/n[:,None].clip(min=1),n

def summary(data,ref=None):
    codes_all=data['codes']
    w,r=codes_all[:,:,:2].reshape(-1,2).T
    obs=data['obs'].reshape(len(w),-1)
    conditions=tags(obs)
    y=data['y'].reshape(len(w),-1)
    names=list(TAG_LABELS)
    tbar,_=stats(w,conditions)
    effects=transforms(obs)
    rmean,_=stats(r,effects)
    effects-=rmean[r]
    scale=effects.std(axis=0,dtype=float).clip(.02) if ref is None else ref['scale']
    effects/=scale
    signed,count=stats(w,effects)
    actual,_=stats(w,y)
    med=np.stack([np.median(obs[w==j],axis=0) for j in range(32)])
    n=np.stack([np.bincount(v,minlength=32) for v in codes_all[:,:,0]])
    signs=[];weeks=[]
    for j,symbol in enumerate(data['assets']):
        k=codes_all[j,:,0]
        values=effects.reshape(*codes_all.shape[:2],-1)[j].copy()
        # Within-asset residuals compare against this market at its own R.
        base,_=stats(codes_all[j,:,1],values)
        values-=base[codes_all[j,:,1]]
        v,_=stats(k,values)
        signs.append(v)
        days=(data['t']//86400).astype(int)
        weeks.append([(np.unique(days[k==a])).size for a in range(32)])
    counts=np.bincount(w,minlength=32)
    nearest=[]
    for k in range(32):
        candidates=np.flatnonzero(w==k)
        nearest.append(int(candidates[data['dist'].ravel()[candidates].argmin()]))
    mask=(n>=20)&(np.asarray(weeks)>=3)
    return dict(n=counts,median=med,scale=scale,effect=signed,market_count=n,market_effect=np.stack(signs),
            market_mask=mask,market_names=data['assets'],tags=tbar,tbase=conditions.mean(0),
            actual=actual,selection=nearest,time=data['t'],hits=(conditions.any(axis=1)).mean(),
            ybar=y.mean(0))
def key_features(tr):
    order=np.argsort(-np.abs(tr['effect']),axis=1)
    keys=[]
    for row in order:
        selected=[]
        families=[]
        for j in row:
            group=FAMILY[HISTORY_NAMES[j]]
            if group not in families:
                selected.append(j)
                families.append(group)
            if len(selected)==2:
                break
        keys.append(selected)
    return np.array(keys)


def identify(ref,s,features):
    # The identities below are a descriptive recovery score. They are not
    # used to move cluster centers or reinterpret a fold.
    dist=np.mean((s['effect'][:,None,:]-ref['effect'][None,:,:])**2,axis=2)
    order=np.argsort(dist,axis=1)
    rank=1+(order.argsort(axis=1))[np.arange(32),np.arange(32)]
    def picked(m):
        return np.take_along_axis(m,features,axis=1)
    sign=np.sign(picked(ref['effect']))
    same=picked(s['effect'])*sign>0
    mask=s['market_mask']
    matched=np.take_along_axis(s['market_effect'],features[None,:,:],axis=2)*sign[None,:,:]>0
    counts=(matched&mask[:,:,None]).sum(axis=0)
    support=mask.sum(axis=0)
    return dict(rank=rank,same=same,n_market=support,n_same=counts,nearest=order[:,0],
            stats=dict(top1=int((rank==1).sum()),top3=int((rank<=3).sum()),medianRank=float(np.median(rank)),
               first=int(same[:,0].sum()),both=int(same.all(1).sum()),eligible=int(mask.sum()),
               primaryConsistent=int(counts[:,0].sum()),support3=int((support>=3).sum())))
def population():
    summaries={}
    for key,name in STAGES.items():
        d=load_obs('blind',name)
        summaries[key]=summary(d,summaries.get('sep'))
        del d
    f=key_features(summaries['sep'])
    for key,s in summaries.items():
        s['check']=identify(summaries['sep'],s,f)
    return summaries,f


if __name__=='__main__':
    data,positions=population()
    for key,v in data.items():
        print(key,v['check']['stats'],'tag coverage',np.round(v['hits'],3))
    tr=data['sep']
    for i,idx in enumerate(positions):
        print(f'W{i:02}',end=' ')
        for j in idx:
            print(HISTORY_NAMES[j],*[round(s['effect'][i,j],2) for s in data.values()],end=' | ')
        print('matched',*[d['check']['rank'][i] for d in list(data.values())[1:]],'asset',data['dec']['check']['n_same'][i],data['dec']['check']['n_market'][i])
