"""Public Binance spot archive reader, using the exchange's SHA-256 file for each zip."""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from zipfile import ZipFile
import os
import time
import sys
import numpy as np
import subprocess
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import CACHE,HOME,ROOT,NEW,blocks,save,utc

def download(url,path):
    part=path.with_suffix(path.suffix+'.part')
    path.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['curl','--proto','=https','-fsSL','--connect-timeout','12','--max-time','300',
                    '--retry','3','--retry-all-errors','-o',str(part),url],check=True)
    part.replace(path)

def archive(sym,day,kind,target=None):
    file=f"{sym}USDT-{kind}-{day}.zip"
    if target is None:
        target=HOME/('week-dec23' if day.startswith("2026-12") else 'field/market')/file
    grade='daily' if len(day)>7 else 'monthly'
    channel=f"trades/{sym}USDT" if kind=='trades' else f"klines/{sym}USDT/{kind}"
    url=f"https://data.binance.vision/data/spot/{grade}/{channel}/{file}"
    proof=target.with_suffix('.zip.CHECKSUM')
    if not proof.is_file():download(url+'.CHECKSUM',proof)
    if not target.is_file():download(url,target)
    wanted=proof.read_text().split()[0]
    with target.open("rb") as f:
        h=sha256()
        for buf in iter(lambda:f.read(1<<20),b""):h.update(buf)
    if h.hexdigest()!=wanted:raise ValueError("exchange SHA256 mismatch "+target.name)
    return target,wanted

def ingest(sym,day,kind):
    f,h=archive(sym,day,kind)
    with ZipFile(f) as zp,zp.open(f.stem+'.csv') as w:
        z=np.loadtxt(w,delimiter=',',usecols=(0,1,2,3,4,7,8,10,6))
    step=1 if kind=='1s' else 60
    start=utc(day); ts=np.arange(start,start+86400,step)
    np.testing.assert_array_equal(z[:,0],ts*1000000)
    np.testing.assert_array_equal(z[:,8],(ts+step)*1000000-1)
    z[:,(0,8)]/=1000
    return z,h

from engine.grid import grid

def day(pair):
    sym,date=pair
    f=CACHE/"market"/f"{sym}-{date}-cells.npz"
    if not f.exists():
        sec,a=ingest(sym,date,'1s')
        mins,b=ingest(sym,date,'1m')
        g=grid(sec,mins)
        save(f,g=g,sha=np.array([a,b]))
    return f

def make(sym,dates,dest,pool):
    f=CACHE/dest/f"{sym}.npz"
    if f.exists():return
    paths=pool.map(day,[(sym,d) for d in dates])
    tapes=[]; info=[]
    for d,p in zip(dates,paths):
        with np.load(p) as v:
            tapes.append(v['g'])
            info.append(dict(day=d,sec=str(v['sha'][0]),minute=str(v['sha'][1])))
    b,t=blocks(np.concatenate(tapes))
    save(f,b=b,t=t,description=json.dumps(dict(asset=sym,archives=info)))

def build(names,dates,dest,n=4):
    with ThreadPoolExecutor(n) as pool:
        for s in names:
            try:
                make(s,dates,dest,pool)
                print("ready",s,flush=True)
            except Exception as e:
                print(s,'unavailable',str(e).splitlines()[0][:160],flush=True)

if __name__=='__main__':
    build(NEW,[f"2026-12-{i:02d}" for i in range(1,31)],'blind')

