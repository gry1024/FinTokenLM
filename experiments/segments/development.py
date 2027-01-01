"""Optional November frequency comparison using the frozen parameters.
No fitting, no December data. The archive contains paired time-level losses.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from protocol import (BASE,CAPACITIES,ROOT,HOME,utc,units,measures,targets,encode,features,predict,weights)

SOURCE=('1INCH AAVE ACH ADA ALGO API3 APT ARB ARPA ASTR ATOM AVAX AXS BAT BCH BEL BNB BTC C98 CHR CHZ '
        'COMP COTI CRV DASH DOGE DOT EGLD ENS ETC ETH FIDA FIL FLUX GALA GLM GMT GRT HBAR ICP ID ILV IMX '
        'KAVA LINK LTC NEAR NEO ONE RENDER RUNE SAND SEI SOL STX SUI TAO TIA TRX UNI WLD XLM XRP').split()
GROUPS={'base':BASE,'transfer':[a for a in SOURCE if a not in BASE]}
START=utc('2026-09-01')
STOP=utc('2026-11-30')+86400
TIMES=np.arange(utc('2026-11-01'),STOP-3900+1,1200)
FILE=ROOT/'data/results'/'development.npz'


def records(asset):
    cells=np.zeros(((STOP-START)//15,4))
    for month in ('09','10','11'):
        raw=np.fromfile(HOME/f'{asset}USDT-trades-2026-{month}.bin',dtype='<f8').reshape(-1,14)
        index=raw[:,0].astype('i8')-START//15
        assert index[0]>=0 and index[-1]<len(cells) and not raw[:,12].any()
        cells[index]=raw[:,4:8]
        if month=='09' and index[0]>0:
            cells[0,0]=raw[0,1]
    loc=np.maximum.accumulate(np.where(cells[:,0]>0,np.arange(len(cells)),0))
    cells[:,0]=cells[loc,0]
    unit=units(asset)
    x=measures(cells,unit)
    packets=encode(x,unit)
    label=targets(x,(TIMES-START)//15)>1
    return packets,label


def recalculate():
    models=weights()
    output={'t':TIMES}
    f=(TIMES-START)//1200-1
    for name,assets in GROUPS.items():
        scores={k:[] for k in ('clock_7','clock_15','variance_7','variance_15')}
        for i in range(0,len(assets),7):
            batch=assets[i:i+7]
            print(name,batch,flush=True)
            rows=[records(a) for a in batch]
            y=np.stack([label for _,label in rows])
            for method in ('clock','variance'):
                x=np.vstack([features(z,method,f,TIMES) for z,_ in rows])
                for capacity in CAPACITIES:
                    key=f'{method}_{capacity}'
                    p=predict(models[key],x).reshape(y.shape)
                    scores[key].append((p-y)**2)
        for key,parts in scores.items():
            output[name+'_'+key]=np.vstack(parts).mean(axis=0)
    return output


def paired(x,z,steps):
    # Match the original development bootstrap. The 24h and 168h draws
    # consume their own random blocks in the same sequence as the 72h draws.
    rng=np.random.default_rng(3247)
    result={}
    for h in (24,72,168):
        width=steps*h
        n=len(x)
        count=(n+width-1)//width
        start=rng.integers(0,n,(5000,count))
        length=np.minimum(width,n-width*np.arange(count))
        def sample(v):
            sums=np.r_[0.,np.tile(v,2).cumsum()]
            return (sums[start+length]-sums[start]).sum(axis=1)
        result[h]=np.quantile(100*(1-sample(x)/sample(z)),[.025,.975])
    return 100*(1-x.mean()/z.mean()),result[72]


def report(data):
    for name in GROUPS:
        for freq in ('all','hour'):
            keep=(TIMES%3600==0) if freq=='hour' else np.ones(len(TIMES),bool)
            for k in CAPACITIES:
                a=data[f'{name}_variance_{k}'][keep]
                b=data[f'{name}_clock_{k}'][keep]
                gain,interval=paired(a,b,1 if freq=='hour' else 3)
                print(name,freq,k,len(a),round(a.mean(),8),round(b.mean(),8),
                      round(gain,4),np.round(interval,4))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',action='store_true')
    opt=parser.parse_args()
    with np.load(FILE,allow_pickle=False) as z:
        cached=dict(z)
    np.testing.assert_equal(cached['t'],TIMES)
    if opt.raw:
        recomputed=recalculate()
        for key,v in cached.items():
            np.testing.assert_allclose(recomputed[key],v,atol=1.e-11,rtol=1.e-11)
        print('Recomputed November losses agree.')
    report(cached)
