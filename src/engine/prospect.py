"""Issue forecasts before the target window, keep the inputs and score on maturity.

No prediction is created for a past cutoff. A later packet can settle an old call.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import json
import os
import time

import numpy as np

from .market import ROOT,BASE,GATE,iso,save
from .feed import Tape,PRELOAD,now,arrays
from .runtime import Engine,session

def dump(d):
    return json.dumps(d,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()

def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()

def announce(p,d):
    tmp=p.with_suffix(".writing")
    with tmp.open("wb") as f:
        f.write(dump(d))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)

def manifest():
    entries=[ROOT/"src/engine"/(k+'.py') for k in
             ("market","fields","codec","law","grid","feed","runtime","prospect","secondary")]
    entries += [ROOT/'forward.py',ROOT/'docs'/'前瞻方案.md']
    entries += [p for folder in ("models","field_words") for p in (ROOT/folder).rglob("*")
                if p.is_file() and '__pycache__' not in p.parts and p.suffix in
                 ('.json','.npz','.py','.txt','.bin','.model','.npy')]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(entries)}

def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def receipts(folder):
    return [read(f) for f in sorted((Path(folder)/"calls").glob("*.json"))]

def results(folder):
    return {r['origin']:r for r in
            (read(p) for p in sorted((Path(folder)/"actual").glob("*.json")))}

def iterate(folder,after=0):
    folder=Path(folder)
    tape=Tape()
    for p in sorted((folder/"data").glob("*.npz")):
        d=arrays(p)
        if list(d["assets"])!=tape.names:raise ValueError("wrong market order")
        tape.append(d["g"],d["m"])
        if tape.stop>after:yield tape

def table(folder):
    d=Path(folder); done=results(d); calls=receipts(d)
    for c in calls:
        if c['valid'] and c['origin'] in done:
            r=arrays(d/'pred'/(str(c["origin"])+".npz"))
            yield r,np.array(done[c["origin"]]["rv"])/(GATE*r["units"])

class Book:
    def __init__(self,folder,start,last,extra=True):
        self.folder=Path(folder)
        for name in ('calls','data','pred','actual'):
            (self.folder/name).mkdir(exist_ok=True,parents=True)
        self.start=start
        self.last=last
        self.engine=Engine()
        self.extra=None
        if extra:
            from .secondary import Auxiliary
            self.extra=Auxiliary()
        conf=dict(version=1,first=start,last=last,lag=300,horizon=3600,step=300,
                  assets=sorted(BASE),parameters=self.engine.parameters,
                  files=manifest(),auxiliary=extra)
        p=self.folder/"spec.json"
        if p.exists():
            if conf!=read(p):raise ValueError("the run settings differ from the initial manifest")
        else:announce(p,conf)
        self.prev=digest(p)
        self.pending=set()
        self.attempted=set()
        for c in receipts(folder):
            self.prev=digest(self.path("calls",c['origin'],"json"))
            if c['valid']:self.pending.add(c["origin"])
            self.attempted.add(c["origin"])
        self.pending-=set(results(folder))
        self.ingested=None
        self.tape=Tape()
        for _ in iterate(folder):
            self.tape=_
            self.ingested=_.stop
        if self.ingested is None and PRELOAD.exists():
            w=Tape(PRELOAD)
            if start-25*3600<w.stop<=start:self.tape=w

    def path(self,sub,t,suffix):
        return self.folder/sub/f"{t}.{suffix}"

    def receive(self,t):
        if self.ingested==t:return
        self.tape.update(t)
        packet=self.tape.packet(self.ingested)
        save(self.path("data",t,"npz"),**packet)
        self.ingested=t

    def issue(self,t,clock):
        if t in self.attempted or not self.start<=t<=self.last:return
        if clock<t*1000 or clock>=(t+300)*1000:
            raise ValueError("outside of the issue window")
        inputs=self.tape.view()
        r=self.engine.snapshot(inputs)
        if int(r['origin'])!=t:raise ValueError("invalid origin")
        if self.extra:r.update(self.extra.snapshot(inputs,self.engine.units))
        pred=self.path("pred",t,"npz")
        save(pred,**r)
        with pred.open("rb+") as f:os.fsync(f.fileno())
        seal=dict(origin=t,after=t+300,end=t+3900,previous=self.prev,
                  data=digest(self.path("data",t,"npz")),pred=digest(pred),
                  received_after_ms=clock,watch=session(r))
        stamp=now()
        seal.update(issued_ms=stamp,valid=t*1000<=stamp<(t+300)*1000)
        out=self.path('calls',t,'json')
        announce(out,seal)
        self.prev=digest(out)
        self.attempted.add(t)
        if seal["valid"]:self.pending.add(t)
        print(iso(t),"sealed" if seal["valid"] else "late",round(stamp/1000-t,1),
              *seal["watch"]["word"],"gate=",np.round(np.max(r['word'][:,50]),3),flush=True)

    def settle(self):
        matured=[u for u in sorted(self.pending) if self.tape.stop>=u+3900]
        if not matured:return
        stamp=now()
        for u in matured:
            if stamp<(u+3900)*1000:continue
            tape=self.tape
            if u+285<tape.start:
                tape=Tape().update(u+3900)
                save(self.path("recovered",u,"npz"),**tape.packet())
            rv=tape.actual(u)
            gates=np.array([self.engine.units[a][0]*GATE for a in tape.names])
            alarm=np.array(tape.names)[rv>gates].tolist()
            obs=dict(origin=u,start=u+300,end=u+3900,asof_ms=stamp,
                     assets=tape.names,rv=rv.tolist(),above=alarm,
                     receipt=digest(self.path("calls",u,"json")))
            announce(self.path("actual",u,"json"),obs)
            print(iso(u),"matured",*alarm,flush=True)
            self.pending.remove(u)

    def stream(self):
        """A bounded live study. Delay at most one tick once trading resumes after an outage."""
        print('window',iso(self.start),iso(self.last),'manifest',digest(self.folder/'spec.json'),flush=True)
        stop=self.last+3900
        t=self.start if self.ingested is None else self.ingested
        while True:
            try:
                clock=now()
                current=(clock//1000-4)//300*300
                t=max(t,min(stop,current))
                if current<t:
                    time.sleep(min(240,max(.3,t+4.5-clock/1000)))
                    continue
                self.receive(t)
                self.issue(t,clock)
                self.settle()
                if t>=stop and not self.pending:break
                t=min(t+300,stop)
            except Exception as e:
                with (self.folder/'incidents.jsonl').open('ab') as f:
                    f.write(dump(dict(utc=int(time.time()),t=t,error=str(e)[:500]))+b"\n")
                print(iso(t),repr(e)[:400],flush=True)
                time.sleep(10)
        self.tape.save()
        print("settled",len(results(self.folder)),"out of",(self.last-self.start)//300+1,flush=True)

