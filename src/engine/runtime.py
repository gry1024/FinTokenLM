"""Inference on the CPU from public, portable parameter arrays. No serialized Python objects."""
from __future__ import annotations
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

from .market import ROOT,GATE,BASE,blocks
from .fields import values
from .codec import GRID,AT,forecast,predicted_cdf,encode,quantile

def signature(folder):
    h=sha256()
    for p in sorted(Path(folder).glob("*")):
        if p.is_file():
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()

class Engine:
    def __init__(self,root=None,units=None):
        root=Path(root or ROOT/"src/models")
        self.root=root
        self.parameters=signature(root)
        self.units=units if units is not None else json.loads((root/'units.json').read_text())
        self.meta=json.loads((root/'fit.json').read_text())
        self.names=self.meta['names']
        self.models={k:json.loads((root/(k+'.json')).read_text()) for k in self.meta["groups"]}
        with np.load(root/'dictionary.npz') as z:
            self.book=dict(table=z['law'],centers=z['law'],metric=z['metric'],columns=z['columns'])
            if not np.array_equal(z['grid'],GRID):raise ValueError("different distribution support")
        with np.load(root/'simple.npz') as z:self.iso=(z["x"],z["y"])

    def run(self,x):
        x=np.asarray(x,dtype=np.float32)
        law={k:predicted_cdf(forecast(models,x,self.names)) for k,models in self.models.items()}
        idx=encode(self.book,law['trade'])
        law["word"]=self.book["table"][idx]
        s=x[:,self.names.index('S')].astype('d')
        iso=np.interp(s,*self.iso)
        return dict(ids=idx.astype('u1'),ratio=s/GATE,simple=iso,curves=law)

    def snapshot(self,tape):
        history=[];assets=[];scale=[];counts=[];spot=[];stamps=[]
        for a in sorted(tape):
            g=tape[a]
            if len(g)!=6000:raise ValueError(f"{a} needs exactly 25 closed hours")
            b,t=blocks(g)
            field,names,_=values(b,t,np.asarray(self.units[a]))
            if names!=self.names:raise ValueError("model schema mismatch")
            assets.append(a);history.append(field[-12:]);scale.append(self.units[a][0])
            counts.append(g[-240:,5].sum())
            spot.append(g[-1,4])
            stamps.append(int(t[-1]))
        if len(set(stamps))!=1:raise ValueError("markets not synchronized")
        batch=self.run(np.vstack(history))
        ix=np.arange(len(assets))*12+11
        return dict(assets=np.array(assets),origin=stamps[0],units=np.asarray(scale),count=np.asarray(counts),
                    last=np.asarray(spot),word_ids=batch['ids'].reshape(-1,12),
                    ratio=batch['ratio'][ix],simple=batch['simple'][ix],
                    **{k:z[ix] for k,z in batch['curves'].items()})

def ranked(a,v,k):
    return np.lexsort((np.asarray(a),-np.asarray(v)))[:k]

def session(data,k=2):
    a=data["assets"]
    p={name:data[name][:,AT] for name in ('word','trade','candle','har')}
    p['simple']=data['ratio']
    return {name:list(map(str,a[ranked(a,v,k)])) for name,v in p.items()}

def details(data):
    gates=data['units']*GATE
    return [dict(asset=str(a),word=int(data["word_ids"][i,-1]),p=float(data["word"][i,AT]),
                 gate=float(gates[i]),median=float(quantile(data['word'][i],.5)*gates[i]),
                 p90=float(quantile(data['word'][i],.9)*gates[i]))
            for i,a in enumerate(data["assets"])]

