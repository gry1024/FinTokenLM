"""Closed 15-second cells to five-minute blocks. UTC, spot, no asset identifiers in features."""
from __future__ import annotations

import os
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("QL_DATA", Path.home()/".cache/quantllm"))
CACHE = HOME/"field"
GATE = 8.754667034436032
BASE = "ADA ASTR ATOM BTC CHR DOT ETC ETH GLM KAVA NEAR ONE STX SUI UNI XLM".split()
NEW = "INJ IOST IOTA JASMY LDO LPT MAGIC MANA OP PORTAL ROSE RSR SKL SNX THETA XTZ".split()
SPARE = ["ZEC","ZIL"]
SOURCE = ("1INCH AAVE ACH ADA ALGO API3 APT ARB ARPA ASTR ATOM AVAX AXS BAT BCH BEL BNB BTC C98 CHR CHZ "
          "COMP COTI CRV DASH DOGE DOT EGLD ENS ETC ETH FIDA FIL FLUX GALA GLM GMT GRT HBAR ICP ID ILV IMX "
          "KAVA LINK LTC NEAR NEO ONE RENDER RUNE SAND SEI SOL STX SUI TAO TIA TRX UNI WLD XLM XRP").split()

def utc(date):
    return int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp())

def iso(t):
    return datetime.fromtimestamp(int(t), timezone.utc).strftime('%Y-%m-%d %H:%M')

def save(path, **arrays):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.npz')
    np.savez_compressed(tmp,**arrays)
    tmp.replace(path)

def cells(raw,start,end,previous=None):
    """For sparse trade snapshots. The first incomplete block is never a scored input."""
    if not len(raw) or np.any(raw[:,12]) or not np.all(np.diff(raw[:,0])>0):
        raise ValueError("unusable trade grid")
    n=(end-start)//15
    j=raw[:,0].astype(int)-start//15
    if j[0]<0 or j[-1]>=n:
        raise ValueError("market date outside file")
    a=np.zeros((n,8))
    a[:,0]=np.arange(n)+start//15
    a[j]=raw[:,:8]
    if j[0]>0:
        a[0,4]=previous if previous is not None else raw[0,1]
    empty=a[:,5]==0
    last=np.maximum.accumulate(np.where(empty,0,np.arange(n)))
    a[empty,1:5]=a[last[empty],4,None]
    return a

# The first 11 quantities can be formed from five one-minute OHLCV, count and buy-quote records.
COLUMNS=("r","range","path1","rv1","n","q","flow","active1","flow1","last1","close_range",
         "rv","rvmax","path","active","changes","vol25","endrv","endn","peakn","rmax","flip","flow15","qmax","signed_reversal")
def blocks(g,previous=None):
    """Raw block fields in basis points or absolute counts. No normalization or future access."""
    if len(g)%20 or g[0,0]%20 or not np.all(np.diff(g[:,0])==1):
        raise ValueError("expected contiguous 15 second grid on a 5 minute boundary")
    m=g.reshape(-1,20,g.shape[1])
    c=m[:,:,4]
    n=m[:,:,5]; q=m[:,:,6]; flow=m[:,:,7]
    r=np.diff(np.log(c.ravel()),prepend=np.log(previous or c[0,0])).reshape(c.shape)*1e4
    minute=r.reshape(-1,5,4).sum(-1)
    h=np.where(n>0,m[:,:,2],0).max(1)
    l=np.where(n>0,m[:,:,3],np.inf).min(1)
    h=np.where(h==0,c[:,-1],h); l=np.where(l==np.inf,c[:,-1],l)
    span=np.log(h/l)*1e4
    total=n.sum(1); amount=q.sum(1); v=r*r
    d=np.maximum(v.sum(1),1e-8)
    prices=np.log(c[:,-1]/l)*1e4
    col=[r.sum(1),span,np.abs(minute).sum(1),np.sqrt((minute**2).sum(1)),
        total,amount,flow.sum(1)/np.maximum(amount,1e-8),
        (n.reshape(-1,5,4).sum(2)>0).sum(1),
        np.abs(flow.reshape(-1,5,4).sum(2)).sum(1)/np.maximum(amount,1e-8),minute[:,-1],
        np.where(span>0,2*prices/np.maximum(span,1e-8)-1,0),
        np.sqrt(v.sum(1)),np.sqrt(v.max(1)),np.abs(r).sum(1),(n>0).sum(1),(v>0).sum(1),
        np.sqrt(v[:,:5].sum(1)),np.sqrt(v[:,-5:].sum(1)),n[:,-5:].sum(1),n.max(1),
        r[np.arange(len(r)),v.argmax(1)],(r[:,:-1]*r[:,1:]).sum(1)/d,
        np.abs(flow).sum(1)/np.maximum(amount,1e-8),q.max(1)/np.maximum(amount,1e-8),
        np.where(np.sign(flow.sum(1))!=np.sign(r.sum(1)),np.abs(r.sum(1)),0)]
    return np.column_stack(col),m[:,0,0].astype('i8')*15+300

