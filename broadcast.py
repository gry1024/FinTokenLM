"""Finite prospective study for an eight-word broadcast shared across disjoint markets."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent
for _d in ("src", "data", "experiments"):
    _p = str(_ROOT / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
from pathlib import Path
from argparse import ArgumentParser
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import numpy as np
from engine.market import ROOT,BASE,CACHE,utc,iso,save
from engine.runtime import Engine
from engine.codec import AT
from engine.feed import Tape,arrays,now
from engine.relay import historical_state,CLIENTS
from engine.common_word import CommonWord
from engine.prospect import Book,read,digest,receipts,results,announce

WARM=CACHE/'ticker'/'clients.npz'

class ClientTape(Tape):
    def __init__(self,warm=None):super().__init__(warm,names=CLIENTS)
    def save(self,path=WARM):super().save(path)

class BroadcastRun(Book):
    def __init__(self,folder,source,start,last):
        self.folder=Path(folder)
        self.source=Path(source)
        self.engine=Engine()
        self.shared=CommonWord()
        if self.shared.spec['teacher']!=self.engine.parameters:raise ValueError("different encoder")
        self.start=start
        self.last=last
        for k in ('calls','data','pred','actual'):
            (self.folder/k).mkdir(exist_ok=True,parents=True)
        root=self.source/'spec.json'
        initial=read(root)
        if initial['parameters']!=self.engine.parameters:raise ValueError("different source version")
        if not initial['first']<=start<=last<=initial['last']:raise ValueError("time outside source window")
        files=['src/engine/relay.py','src/engine/common_word.py','src/relay/market.json','docs/广播前瞻.md','broadcast.py']
        spec=dict(root=digest(root),first=start,last=last,assets=sorted(CLIENTS),senders=sorted(BASE),
                  parameters=self.engine.parameters,files={k:digest(ROOT/k) for k in files})
        p=self.folder/'spec.json'
        if p.exists():
            if spec!=read(p):raise ValueError("different run settings")
        else:announce(p,spec)
        self.prev=digest(p)
        self.attempted=set();self.pending=set()
        for item in receipts(self.folder):
            t=item['origin']
            self.prev=digest(self.path('calls',t,'json'))
            self.attempted.add(t)
            if item['valid']:self.pending.add(t)
        self.pending-=set(results(self.folder))
        self.tape=ClientTape()
        self.ingested=None
        for raw in sorted((self.folder/'data').glob("*.npz")):
            packet=arrays(raw)
            self.tape.append(packet['g'],packet['m'])
            self.ingested=self.tape.stop
        if self.ingested is None and WARM.is_file():
            prime=ClientTape(WARM)
            if start-90000<prime.stop<=start:self.tape=prime
        self.senders=Tape()

    def read_source(self,t):
        path=self.source/'calls'/f"{t}.json"
        if not path.is_file():raise RuntimeError("waiting for source receipt")
        if not read(path)['valid']:return None
        for item in sorted((self.source/'data').glob('*.npz')):
            stamp=int(item.stem)
            if stamp>t:break
            if self.senders.stop is not None and stamp<=self.senders.stop:continue
            z=arrays(item)
            self.senders.append(z['g'],z['m'])
        if self.senders.stop!=t:raise ValueError("sender and recipient clocks differ")
        return path

    def issue(self,t,clock):
        if t in self.attempted or not self.start<=t<=self.last:return
        parent=self.read_source(t)
        if parent is None:return
        h,sender,_=historical_state(self.engine,self.senders.view())
        u,client,x=historical_state(self.engine,self.tape.view())
        if not np.array_equal(h,u) or h[-1]!=t:raise RuntimeError("misaligned information")
        local=self.engine.run(x[-1])
        main=local['curves']['trade'][None,:,:]
        result=self.shared.evaluate(sender[-1:],client[-1:],u[-1:],main)
        msg=self.shared.send(sender,h)
        payload=dict(origin=t,assets=np.array(self.tape.names),message=msg,trade=main[0],
                     candle=local['curves']['candle'],har=local['curves']['har'],
                     count=self.tape.g[:,-240:,5].sum(1),last=self.tape.g[:,-1,4],
                     units=np.array([self.engine.units[a][0] for a in self.tape.names]))
        for name,z in result.items():
            if name=='message':continue
            if name in ('community','independent','exact','scalar','level','silence','independent_equal'):
                payload[name]=z[0]
            else:payload[name]=z[0,:,AT]
        path=self.path('pred',t,'npz')
        save(path,**payload)
        with path.open('rb+') as f:os.fsync(f.fileno())
        seal=dict(origin=t,previous=self.prev,source=digest(parent),data=digest(self.path('data',t,'npz')),
                  pred=digest(path),message=int(msg[-1]),after=t+300,end=t+3900)
        stamp=now()
        seal.update(issued_ms=stamp,valid=read(parent)['issued_ms']<=stamp<(t+300)*1000)
        receipt=self.path('calls',t,'json')
        announce(receipt,seal)
        self.prev=digest(receipt)
        self.attempted.add(t)
        if seal['valid']:self.pending.add(t)
        print(iso(t),'word',int(msg[-1]),'valid',seal['valid'],'latency',round(stamp/1000-t,1),flush=True)

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--start',required=True)
    p.add_argument('--last',required=True)
    a=p.parse_args()
    begin=utc(a.start);end=utc(a.last)
    run=BroadcastRun(a.folder,a.source,begin,end)
    if run.ingested is None:
        current=(now()//1000-5)//300*300
        if begin<current:p.error("initial cutoff has passed")
        if current<begin:run.tape.update(current).save()
    run.stream()
if __name__=='__main__':main()

