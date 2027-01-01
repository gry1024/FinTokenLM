"""Build the separate twelve-month rolling study. Stream official files, keep verified block summaries."""
from __future__ import annotations
import sys
import os
import tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from exp.source import archive,grid
from engine.market import CACHE,ROOT,HOME,utc,BASE,save,blocks,cells
ARCH=CACHE/'year'
MONTHS=[str(np.datetime64('2025-04','M')+j) for j in range(16)]

def raw_month(sym,month):
    start=utc(month+'-01')
    stop=utc(str(np.datetime64(month,'M')+1)+'-01')
    days=(stop-start)//86400
    # Temporary directory belongs to this job. Existing archives are reused read-only.
    with tempfile.TemporaryDirectory(dir=ARCH) as tmp:
        file=f"{sym}USDT-1m-{month}.zip"
        m_file=HOME/file
        if not (m_file.exists() and m_file.with_suffix('.zip.CHECKSUM').exists()):
            m_file=Path(tmp)/file
        m_file,msha=archive(sym,month,'1m',m_file)
        with ZipFile(m_file) as zp,zp.open(m_file.stem+'.csv') as f:
            mins=np.loadtxt(f,delimiter=',',usecols=(0,1,2,3,4,7,8,10,6))
        mins[:,[0,8]]//=1000
        np.testing.assert_array_equal(mins[:,0],np.arange(start,stop,60)*1000)
        raw=HOME/f"{sym}USDT-trades-{month}.bin"
        check=raw.with_suffix(".zip.CHECKSUM")
        if raw.exists() and check.exists():
            data=np.fromfile(raw,"<f8").reshape(-1,14)
            if data[0,0]//4==start//60:
                g=cells(data,start,stop,mins[0,1])
                np.testing.assert_array_equal(mins[:,6],g[:,5].reshape(-1,4).sum(1))
                np.testing.assert_allclose(mins[:,4],g[3::4,4],rtol=0,atol=1e-8)
                return g,dict(trades=check.read_text().split()[0],minute=msha)
            del data
        symzip,sha=archive(sym,month,'1s',Path(tmp)/f"{sym}USDT-1s-{month}.zip")
        parts=[]
        with ZipFile(symzip) as zp,zp.open(symzip.stem+'.csv') as f:
            for day in range(days):
                sec=np.loadtxt(f,delimiter=',',usecols=(0,1,2,3,4,7,8,10,6),max_rows=86400)
                sec[:,[0,8]]//=1000
                s=start+day*86400
                np.testing.assert_array_equal(sec[:,0],np.arange(s,s+86400)*1000)
                parts.append(grid(sec,mins[day*1440:(day+1)*1440]))
        return np.concatenate(parts),dict(seconds=sha,minute=msha)

def one(sym):
    prev=None
    for month in MONTHS:
        path=ARCH/f"{sym}-{month}.npz"
        if path.exists():
            with np.load(path) as f:prev=float(f['end'])
            continue
        try:
            # Some official second archives repeat a prefix or full day. Recover
            # from the independent trade archive and reconcile to the 1m feed.
            try:
                if (sym,month) in {("NEAR","2026-05"),("BEL","2026-07")}:
                    raise ValueError("known repeated rows")
                g,src=raw_month(sym,month)
                b,t=blocks(g,prev)
                prev=float(g[-1,4])
            except (ValueError,AssertionError):
                from exp.history import read
                b,t,prev,meta=read(sym,month,prev)
                src=dict(trades=meta['source']['trades'],minute=meta['source']['1m'])
            desc=dict(asset=sym,month=month,records=int(b[:,4].sum()),sha=src)
            save(path,b=b,t=t,end=prev,description=json.dumps(desc))
            print(sym,month,"complete",flush=True)
        except Exception as exc:
            print('FAILED',sym,month,str(exc)[:200],flush=True)
            return sym
    return None

if __name__=='__main__':
    ARCH.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(3) as pool:
        failed=[z for z in pool.map(one,sys.argv[1:] or BASE) if z]
    if failed:raise RuntimeError(failed)

