"""Rebuild the model history from closed trade archives. No December prices used here."""
from __future__ import annotations
import argparse
import os
import io
import subprocess
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile
from pathlib import Path
import json
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import CACHE, HOME, ROOT, BASE, SOURCE, NEW, SPARE, cells, blocks, save, utc

def path(sym,month,kind):
    return HOME/f"{sym}USDT-{kind}-{month}.zip"

def reducer():
    src=ROOT/'src/exp'/'reduce.cpp'
    exe=CACHE/("reduce-"+sha256(src.read_bytes()).hexdigest()[:12])
    if not exe.exists():
        exe.parent.mkdir(parents=True,exist_ok=True)
        tmp=exe.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run(["c++","-O3","-std=c++17",str(src),"-o",str(tmp)],check=True)
        tmp.replace(exe)
    return exe

def build_archives(sym,month):
    file=path(sym,month,"trades")
    binary=file.with_suffix(".bin")
    for key in ["trades","1m"]:
        f=path(sym,month,key)
        from exp.source import archive
        archive(sym,month,key,target=f)
    if not binary.exists():
        tmp=binary.with_suffix(".part")
        with tmp.open("wb") as out,subprocess.Popen(["unzip","-p",str(file)],stdout=subprocess.PIPE) as stream:
            subprocess.run([reducer()],stdin=stream.stdout,stdout=out,check=True)
            stream.stdout.close()
            if stream.wait():raise RuntimeError(file)
        tmp.replace(binary)
    return binary

def read(sym,month,prev=None):
    start=utc(month+"-01")
    end=utc(str(np.datetime64(month,"M")+1)+"-01")
    source=build_archives(sym,month)
    raw=np.fromfile(source,"<f8").reshape(-1,14)
    g=cells(raw,start,end,prev)
    z,t=blocks(g,prev)
    m=path(sym,month,"1m")
    with ZipFile(m) as store, store.open(store.namelist()[0]) as f:
        minutes=np.loadtxt(f,delimiter=",",usecols=(0,4,7,8,10))
    np.testing.assert_array_equal(minutes[:,0]//1000000,np.arange(start,end,60))
    valid=(np.cumsum(minutes[:,3])>0) if prev is None else slice(None)
    np.testing.assert_allclose(minutes[valid,1],g[3::4,4][valid],rtol=0,atol=1e-8)
    np.testing.assert_array_equal(minutes[:,3],g[:,5].reshape(-1,4).sum(1))
    np.testing.assert_allclose(minutes[:,2],g[:,6].reshape(-1,4).sum(1),rtol=2e-7,atol=.005)
    np.testing.assert_allclose(minutes[:,4],((g[:,6]+g[:,7])/2).reshape(-1,4).sum(1),rtol=2e-7,atol=.005)
    checks={k:path(sym,month,k).with_suffix(".zip.CHECKSUM").read_text().split()[0] for k in ('trades','1m')}
    return z,t,g[-1,4],dict(month=month,source=checks,n=int(g[:,5].sum()),minutes=len(minutes))

def prepare(sym):
    months=['2026-08'] if sym in NEW+SPARE else ['2026-%02d'%i for i in (8,9,10,11)]
    file=CACHE/'slices'/f"{sym}.npz"
    if file.exists():
        with np.load(file) as f:
            return json.loads(str(f['description']))
    q=[];ts=[];prev=None;meta=[]
    for month in months:
        z,t,prev,proof=read(sym,month,prev)
        q.append(z);ts.append(t);meta.append(proof)
    first=q[0][1:]
    unit=np.median(first[:,[11,5,4]],axis=0)
    unit[1:]=np.maximum(unit[1:],1.)
    if unit[0]<=.05: raise ValueError('zero scale '+sym)
    # Reproduce the thresholds issued in the previous live demonstration.
    base=ROOT/'data/assets'/'original16.json'
    if sym in BASE:
        unit=np.array(json.loads(base.read_text())[sym])
    data=dict(asset=sym,scale=unit.tolist(),archives=meta)
    save(file,b=np.vstack(q),t=np.concatenate(ts),description=json.dumps(data))
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('names',nargs='*')
    args=p.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        res=list()
        for m in pool.map(prepare,args.names or sorted(SOURCE+NEW+SPARE)):
            print(m['asset'],sum(v['n'] for v in m['archives']),m['scale'][0],flush=True)
            res.append(m)
    if not args.names:
        (ROOT/'data/assets/sources.json').write_text(json.dumps(res,indent=1))

