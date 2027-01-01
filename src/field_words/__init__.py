"""A second-stage, conditional vocabulary for a continuous risk forecaster.

Input is one closed 25-hour tape per instrument. Only 24h of features are used.
Inference is deterministic and requires only NumPy and engine.market.blocks.
"""
from pathlib import Path
import json
import numpy as np
from .physical import current

WEIGHTS=Path(__file__).resolve().parent/'weights'


def logistic(x):
    return 1/(1+np.exp(-np.clip(x,-60,60)))


class Trees:
    """Evaluate our fixed, numeric LightGBM trees on finite dense features."""
    def __init__(self,path):
        parts=path.read_text().split('\nTree=')[1:]
        nodes=[dict(line.split('=',1) for line in t.partition('\n\n')[0].splitlines() if '=' in line)
               for t in parts]
        if any(int(t['num_cat']) or int(t['is_linear']) for t in nodes):
            raise ValueError('only numeric, constant-leaf trees are supported')
        width=max(int(t['num_leaves']) for t in nodes)
        def matrix(key,typ=int):
            tab=np.zeros((len(nodes),width),dtype=typ)
            for i,t in enumerate(nodes):
                a=np.fromstring(t[key],dtype=typ,sep=' ')
                tab[i,:len(a)]=a
            return tab
        self.feature=matrix('split_feature')
        self.cut=matrix('threshold',float)
        self.left=matrix('left_child')
        self.right=matrix('right_child')
        self.values=matrix('leaf_value',float)
        self.prob=path.name.startswith('direct')

    def __call__(self,x):
        t=np.arange(len(self.feature))
        i=np.arange(len(x))[:,None]
        at=np.zeros((len(x),len(t)),dtype=int)
        for _ in range(8):
            live=at>=0
            if not np.any(live):
                break
            node=np.maximum(0,at)
            left=x[i,self.feature[t,node]]<=self.cut[t,node]
            at=np.where(live,np.where(left,self.left[t,node],self.right[t,node]),at)
        if np.any(at>=0):
            raise ValueError('unexpected tree depth')
        y=self.values[t,-at-1].sum(1)
        return logistic(y) if self.prob else y


class Engine:
    def __init__(self,weights=WEIGHTS):
        weights=Path(weights)
        schema=self.schema=json.loads((weights/'schema.json').read_text())
        self.grid=np.array(schema['grid'])
        self.at=int(np.searchsorted(self.grid,1.))
        self.gate=schema['gate']
        self.models={k:[Trees(p) for p in sorted(weights.glob(k+'_*.txt'))]
                     for k in ('direct','location','scale')}
        if any(len(v)!=2 for v in self.models.values()):
            raise ValueError('missing model')
        with np.load(weights/'laws.npz',allow_pickle=False) as f:
            self.sd=f['sd'].astype(float)
            self.res=f['residual']
            self.books=[]
            for j in range(schema['nbooks']):
                left,right,feat,cut,cl=[f[k+str(j)] for k in ('left','right','feat','cut','class')]
                leaves=np.flatnonzero(left<0)
                pools=[self.res[cl==i] for i in range(len(leaves))]
                self.books.append((left,right,feat,cut,leaves,pools))

    def mean(self,k,x):
        return np.mean([m(x) for m in self.models[k]],axis=0)

    def context(self,x):
        x=np.asarray(x,dtype='f')
        if x.ndim!=2 or x.shape[1]!=75 or not np.isfinite(x).all():
            raise ValueError('need 75 finite features')
        levels=np.maximum(x[:,self.schema['anchor_ix']].astype(float),.04)
        a=np.prod(levels**[.1,.35,.25,.15,.15],axis=1)
        h=np.empty((len(x),78),dtype='f')
        h[:,:75]=x
        h[:,:33]=np.log(np.maximum((x[:,:33]+.1)/a[:,None],.001))
        for j in self.schema['log_ix']:
            h[:,j]=np.log1p(np.maximum(0,h[:,j]))
        h[:,75]=np.log(a)
        adj=self.mean('location',h[:,:76])
        sigma=np.maximum(.08,self.mean('scale',h[:,:76]))
        h[:,76]=np.log(sigma)
        h[:,77]=adj
        return h,np.log(a+.1)+adj,sigma

    def codes(self,h,book):
        left,right,feat,cut,leaves,_=book
        node=np.zeros(len(h),dtype=int)
        mass=np.zeros((len(h),len(left)))
        mass[:,0]=1.
        for i in np.flatnonzero(left>=0):
            f=feat[i]
            d=cut[i]-h[:,f].astype(float)
            hard=node==i
            node[hard]=np.where(d[hard]>=0,left[i],right[i])
            w=logistic(d/(.12*self.sd[f]+.001))
            mass[:,left[i]]=mass[:,i]*w
            mass[:,right[i]]=mass[:,i]*(1.-w)
        return np.searchsorted(leaves,node),mass[:,leaves]

    def tilt(self,s,p):
        """Change only the event probability, preserving both conditional shapes."""
        q=s[:,self.at,None]
        p=p[:,None]
        return np.where(self.grid[None,:]<1.,1-(1-s)*(1-p)/(1-q),s*p/q)

    def matrix(self,x):
        x=np.asarray(x,dtype='f')
        h,mu,sigma=self.context(x)
        direct=self.mean('direct',x)
        z=(np.log(self.grid[None,:]*self.gate+.1)-mu[:,None])/sigma[:,None]
        base=(len(self.res)-np.searchsorted(self.res,z,side='right')+.5)/(len(self.res)+1)
        hard=np.zeros_like(base)
        soft=np.zeros_like(base)
        ids=[]
        for book in self.books:
            code,weight=self.codes(h,book)
            ids.append(code)
            for k,pool in enumerate(book[-1]):
                law=(len(pool)-np.searchsorted(pool,z,side='right')+25*base)/(len(pool)+25)
                sel=code==k
                hard[sel]+=law[sel]
                soft+=weight[:,k,None]*law
        hard/=len(self.books)
        soft/=len(self.books)
        result={'error_direct':self.tilt(base,direct),'error_global':base,'error_words':hard}
        for key,s in [('error_control',base),('error_mix',hard),('error_soft',soft)]:
            result[key]=self.tilt(s,(direct+s[:,self.at])/2.)
        for key,curve in result.items():
            curve[:,-1]=0.
            result[key]=np.clip(curve,0.,1.)
        result['error_ids']=np.column_stack(ids).astype('u1')
        return result

    @staticmethod
    def _current(g,unit):
        try:
            from engine.market import blocks
        except ImportError:
            from ..engine.market import blocks
        g=np.asarray(g,dtype=float)
        scale=float(np.asarray(unit).reshape(-1)[0])
        if (g.shape!=(6000,8) or not np.isfinite(g).all() or (g[:,4]<=0).any()
                or not np.isfinite(scale) or scale<=0):
            raise ValueError('need 25 closed hours and a positive unit')
        b,t=blocks(g)
        return current(b,t[-1],scale,small=False),int(t[-1])

    def snapshot(self,inputs,units=None):
        assets=sorted(inputs)
        if units is None:
            units=self.schema['unit']
        raw=[self._current(inputs[a],units[a]) for a in assets]
        if len({t for _,t in raw})!=1:
            raise ValueError('markets not synchronized')
        return dict(assets=np.asarray(assets),**self.matrix(np.vstack([x for x,_ in raw])))

    def predict(self,g,unit):
        x,_=self._current(g,unit)
        return self.matrix(x)['error_mix'][0]
