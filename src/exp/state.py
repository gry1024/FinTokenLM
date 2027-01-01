"""Candidate predictive-state tests on pre-December data. Tree code vs scalar quantization and continuous controls."""
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from scipy.special import expit,logit
from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from engine.market import GATE,BASE,CACHE,save
from exp.panel import Panel
from exp.trial import score,brief,train,GROUPS

def residual_features(data,names):
    src=dict(zip(names,data.T))
    x={}
    def l(a):return np.log(np.maximum(a,.0001))
    for k in (1,3,12,72,288):
        value=lambda a:src[a+str(k)]
        # Pairings distinguish a sustained burst from an isolated print.
        x['density'+str(k)]=value('changes')
        x['speed'+str(k)]=value('speed')
        x['micro'+str(k)]=value('variance_ratio')
        x['balance'+str(k)]=value('signed')
        x['jolt'+str(k)]=value('jump')
        x['time'+str(k)]=value('traded')
        x['tiny'+str(k)]=value('tick') if k>1 else value('reversal')
        x['direction'+str(k)]=np.abs(value('run'))
        x['mask'+str(k)]=value('body')
        x['depth'+str(k)]=l(1+value('size'))
        x['wedge'+str(k)]=l(value('notional')+.05)-l(value('count')+.05)
        x['revert'+str(k)]=value('reversal')
        if k>1:
            x['burst'+str(k)]=value('shock')
            x['pace'+str(k)]=value('chop')
            x['prop'+str(k)]=value('high')
            x['response'+str(k)]=value('response')
            x['activity'+str(k)]=value('fragment')
            x['silence'+str(k)]=value('quiet')
            x['fast'+str(k)]=l(value('count')+.2)-2*l(value('rv')+.5)
    for i,k in ((1,12),(3,12),(12,72),(12,288),(72,288),(3,288),(3,72),(1,288)):
        for name in ('rv','count','span','changes','notional','path'):
            x[f'{name}_{i}_{k}']=l(src[name+str(i)]+.02)-l(src[name+str(k)]+.02)
    return np.column_stack(list(x.values())),np.array(list(x))

def codes(tree,x):
    leaves=np.where(tree.tree_.children_left<0)[0]
    return np.searchsorted(leaves,tree.apply(x))

def binning(x,train,n):
    return np.searchsorted(np.quantile(x[train],np.arange(1,n)/n),x)

def hist(prob,train,d,y,weight=0):
    def pred(index):
        return np.bincount(prob[train],y[train],minlength=prob.max()+1)[index]
    return (pred(prob[d])+weight)/(np.bincount(prob[train],minlength=prob.max()+1)[prob[d]]+2*weight)

def tree(x,y,tr,n,weights=None):
    m=DecisionTreeRegressor(random_state=197,max_leaf_nodes=n,min_samples_leaf=max(120,int(tr.sum()/(n*8))))
    m.fit(x[tr],y[tr],sample_weight=None if weights is None else weights[tr])
    return m

def check(trial=0):
    p=Panel()
    group,read,val=p.fold()
    fit=p.between('2026-09-01','2026-11-05')
    full=p.X
    subset,ns=residual_features(p.X,p.names)
    reduced='S rv1 rv3 rv12 rv72 rv288 mean3 mean12 mean72 mean288 shock12 chop12 high12 high72 changes12 changes288 traded12 tick12 reversal12 path12 path288 count3 count12 count288 variance_ratio12 micro12 span12 speed12_288'.split()
    lite=p.X[:,[p.names.index(k) for k in reduced]]
    clk=p.X[:,p.cols("time")]
    ks=p.X[:,p.cols(GROUPS["kplus"])]
    har=p.X[:,p.cols(GROUPS["har"])]
    ds=p.X[:,p.cols('dual')]
    dclock=p.X[:,p.cols('dual time')]
    y=p.Y[:,0]/GATE; ev=p.event.astype(float)
    from sklearn.isotonic import IsotonicRegression
    levels=np.array([.5,.75,1.,1.25,1.5,2.,3.])
    gate=(y[:,None]>levels).astype(float)
    residual=np.empty_like(gate)
    learner=[]
    logy=np.log(y.clip(.10,5))
    logs=np.log((p.s/GATE).clip(.10,5))
    for k in range(len(levels)):
        s=IsotonicRegression(out_of_bounds="clip").fit(logs[group],gate[group,k])
        residual[:,k]=gate[:,k]-s.predict(logs)
    shock=np.log(np.maximum(p.Y[:,1],.025)/np.maximum(p.s,.025)).clip(-3,2)
    loggap=(logy-logs).clip(-1,1.5)
    xx=np.c_[residual*np.array([.5,.9,1.45,1.25,1.15,1.,1.]),loggap*.9,shock*.25]
    def run(key,x,train_mask=read,**kw):
        fit=train(x[train_mask],ev[train_mask],**(dict(steps=75,num_leaves=9,min_data_in_leaf=300,seed=141)|kw))
        v=fit.predict(x[val])
        brief(key,score(v,p.event[val],p.a,p.core[val]))
        return v
    def fit_model(key,x,tr,depth=12):
        return train(x[tr],ev[tr],steps=90,num_leaves=depth,min_data_in_leaf=300)
    if trial==0:
        for nm,x in [('dual',ds),('clock',dclock),('HAR',har),('K',ks),('lite',lite),('liteT',np.c_[clk,lite]),('full',full),('comb',np.c_[dclock,subset])]:
            run(nm,x)
        rng=np.random.default_rng(1);shuffled=xx.copy();shuffled[group]=rng.permutation(xx[group])
        ww=tree(subset,xx,group,32)
        print('used words',np.unique(codes(ww,subset)[val]).size)
        print('splits',[(ns[j],round(ww.feature_importances_[j],3)) for j in np.argsort(-ww.feature_importances_)[:8]],flush=True)
        for nm,x,target in [('res.ex',subset,xx),('res.full',full,xx),('res.lite',lite,xx),('raw.lite',lite,gate),('raw.full',full,gate),
                            ('shape',subset,np.clip(subset[:,:22],-3,3)),('shuffle',subset,shuffled)]:
            m=tree(x,target,group,32)
            c=codes(m,x)
            # Target-distilled leaf attributes, fitted solely on early history
            z=m.predict(x)
            run(nm+'+S',np.c_[ds,z])
            run(nm+'+HAR',np.c_[har,z])
            run(nm+'+K',np.c_[ks,z])
        return
    if trial==1:
        for nm,x in [('s',ds),('k',ks),('har',har),('lite',lite),('liteT',np.c_[clk,lite]),('all',full)]:
            run(nm,x,fit)
            m=fit_model(nm,x,group)
            pred=m.predict(x)
            idx=np.searchsorted(np.linspace(.0,1.,32)[1:],pred)
            readout=hist(idx,read,val,ev,.5)
            brief(nm+'.1',score(pred[val],p.event[val],p.a,p.core[val]))
            brief(nm+'.q',score(readout,p.event[val],p.a,p.core[val]))
        return
    if trial==2:
        pieces={'har':har,'clock':dclock,'K':ks}
        ms={}
        for nm,x in [('har',har),('clock',dclock),('K',ks),('all',full),('lite',lite),('liteT',np.c_[clk,lite]),('micro',np.c_[dclock,subset])]:
            m=fit_model(nm,x,group)
            ms[nm]=m.predict(x,raw_score=True)
        for nm,x in pieces.items():
            run(nm,x)
            for tkey in ('all','liteT','micro'):
                raw=ms[tkey]-ms[nm]
                run(tkey+'-'+nm,np.c_[x,raw])
                run(tkey+'-q-'+nm,np.c_[x,binning(raw,group,16)])
                run(tkey+'-p-'+nm,np.c_[x,binning(ms[tkey],group,32)])
                run(tkey+'-c-'+nm,np.c_[x,ms[tkey]])
        return

if __name__=='__main__':
    with threadpool_limits(2):check(int(sys.argv[1]) if len(sys.argv)>1 else 0)

