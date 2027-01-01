"""Same 16 x 30 market-days, emitted once in every representation."""
from common import CACHE,LEX,START,DAYS,DAY,SAME,NEW,CLOCK,digest,np
from packet import encode,decode,frame,pack,WIDTH
from context import levels
from engine.fields import series
from language.lexicon import Lexicon
from language.tape import prepare
from language.stream import cache
from dataclasses import dataclass
from zipfile import ZipFile
from io import BytesIO

SRC_X=(0,1,3,4,5,6,11,12,13,14,15,21,22)
SRC_K=tuple(range(11))
STAMP=digest(LEX)


def spec(k):
    with np.load(CACHE/f"combination/blind/{k}.npz") as z:
        return dict(z)


def frozen_inputs(sym,verify=False):
    j=NEW.index(sym)
    b,t,u=series(sym,"blind")
    if not np.array_equal(t,CLOCK):
        raise ValueError("missing block")
    lex=Lexicon()
    x,k,a,c=prepare(b,t,u)
    xs,ks,_,w,shape=lex.encode(x,k)
    ids=np.column_stack((c,w,shape))
    raw=xs.astype("<f2")
    candle=ks.astype("<f2")
    extras={key:levels.infer(spec(key),x)[0] for key in (*SAME,"past")}
    if verify:
        for name,arr in (("ids",ids),("x",raw),("k",candle)):
            dest=cache("blind")/(name+".npy")
            if dest.is_file() and not np.array_equal(arr,np.load(dest,mmap_mode="r")[j]):
                raise ValueError(f"mismatch {name}")
        with np.load(CACHE/"same_price/blind/client-codes.npz") as z:
            ix=np.searchsorted(t,z["t"][j])
            for key in SAME:
                if not np.array_equal(extras[key][ix],z[key].reshape(z["t"].shape)[j]):
                    raise ValueError(f"mismatch {key}")
        with np.load(CACHE/"combination/blind/client.npz") as z:
            ix=np.searchsorted(t,z["t"])
            for key,v in dict(past=extras["past"],word=w,vol=extras["vol"]).items():
                if not np.array_equal(v[ix],z[key][:,j]):
                    raise ValueError(f"mismatch {key}")
    return b,u,ids,raw,candle,a,extras


def fixed(sym):
    with np.load(CACHE/"src/language/score/blind.npz") as z:
        i=NEW.index(sym)
        slots=(z["t"]-START)//3600-1
        p=np.full(24*DAYS,np.nan,"<f4")
        p[slots]=z["word"][:,i]
        law=np.full((24*DAYS,15),np.nan,"<f4")
        law[slots]=z["word_pars"].reshape(3,len(NEW),len(slots),5)[:,i].transpose(1,0,2).reshape(-1,15)
        q=np.where(np.isfinite(p),np.rint(254*p),255).astype("u1")
        return p,q,law


@dataclass
class Tape:
    name:str
    tag:bytes
    cols:list
    width:tuple=()

    def batches(self,sym,unit):
        """Interleaved homogeneous floats or packed integer lanes. One CRC per UTC day."""
        payload=[]
        nbits=len(self.width)
        if nbits:
            code=np.column_stack(self.cols[:nbits])
            if self.name in ("word","base"):
                out=[]
                for j,block in enumerate(code.reshape(DAYS,288,-1)):
                    wire=encode(block,START+(j+1)*DAY,sym,unit,STAMP)
                    if not np.array_equal(decode(wire,STAMP),block):
                        raise ValueError("failed round trip")
                    out.append(wire)
                return out
            packed=pack(code,self.width)
            payload.append(np.frombuffer(packed,"u1").reshape(DAYS,-1))
        # Preserve numerical types. Homogeneous adjacent fields are interleaved.
        i=nbits
        while i<len(self.cols):
            j=i+1
            while j<len(self.cols) and self.cols[j].dtype==self.cols[i].dtype:
                j+=1
            values=np.ascontiguousarray(np.column_stack(self.cols[i:j]))
            payload.append(values.view("u1").reshape(DAYS,-1)); i=j
        return [frame(self.tag,START+(j+1)*DAY,sym,unit,STAMP,b"".join(a[j].tobytes() for a in payload))
                for j in range(DAYS)]


def model_tapes(ids,x,k,a,extras):
    def coded(key,magic,arr,width):
        return Tape(key,magic,list(arr.T),width)
    yield coded("base",b"QLI1",ids[:,:3],WIDTH[:3])
    yield coded("word",b"QLM1",ids[:,:4],WIDTH)
    yield coded("shape",b"QSH1",ids[:,(0,1,2,4)],WIDTH)
    for name,magic in zip(SAME,(b"QVS1",b"QRS1",b"QAS1")):
        yield coded(name,magic,np.column_stack([ids[:,:3],extras[name]]),WIDTH)
    yield Tape("raw",b"QXX1",[*x.T,a[:,0]])
    yield Tape("raw_word",b"QXW1",[ids[:,3],*x.T,a[:,0]],(5,))
    yield Tape("candle",b"QKK1",[*k.T,a[:,1]])
    yield Tape("R",b"QPR1",[extras["past"]],(5,))
    yield Tape("RW",b"QPW1",[extras["past"],ids[:,3]],(5,5))
    yield Tape("RV",b"QPV1",[extras["past"],extras["vol"]],(5,5))


def upstream(sym):
    """Five-minute source statistics; one-minute archive is never an inference label."""
    days=[f"2026-12-{j+1:02d}" for j in range(DAYS)]
    lines=[]; archive=[]
    for day in days:
        def zipfile(rate):
            return CACHE.parent/f"week-dec23/{sym}USDT-{rate}-{day}.zip"
        cells=CACHE/f"market/{sym}-{day}-cells.npz"
        archive.append(dict(symbol=sym,day=day,zip1s=zipfile("1s").stat().st_size,
                    zip1m=zipfile("1m").stat().st_size,npz15=cells.stat().st_size))
        with ZipFile(zipfile("1m")) as z:
            raw=np.loadtxt(BytesIO(z.read(z.namelist()[0])),delimiter=",",usecols=(0,1,2,3,4,7,10,8))
            if len(raw)!=1440 or np.any(np.diff(raw[:,0])!=60_000_000):
                raise ValueError("unexpected minute coverage")
            lines.append(raw[:,1:])
    return np.vstack(lines),archive


def sources(b,minute):
    # Original quotes have up to eight decimal places. Verify lossless recovery.
    scaled=np.rint(minute[:,:6]*1e8).astype("<i8")
    if not np.allclose(scaled/1e8,minute[:,:6],rtol=0,atol=2e-8):
        raise ValueError("minute decimal scale")
    yield Tape("ohlc",b"QOH1",list(scaled[:,:4].T))
    yield Tape("minute",b"QMN1",[*scaled.T,minute[:,6].astype("<u4")])
    yield from bar_tapes(b)


def bar_tapes(b):
    yield Tape("bar25",b"QBF1",list(b.astype("<f8").T))
    for name,magic,ix in (("barX",b"QBX1",SRC_X),("barK",b"QBK1",SRC_K)):
        yield Tape(name,magic,list(b[:,ix].astype("<f8").T))
        yield Tape(name+"32",magic[:3]+b"2",list(b[:,ix].astype("<f4").T))


def answers(sym):
    p,q,law=fixed(sym)
    yield Tape("out8",b"QO81",[q])
    yield Tape("out16",b"QOH2",[p.astype("<f2")])
    yield Tape("out32",b"QOF1",[p])
    yield Tape("law32",b"QOL1",list(law.T))
