"""QLI1 and QLM1, independent of any predictor. NumPy only."""
import struct,zlib
import numpy as np

FRAME=struct.Struct("<4sI20s3d8sI")
WIDTH=(6,4,4,5)
LIMIT=(48,16,14,32)


def frame(tag,t,symbol,unit,digest,payload):
    h=FRAME.pack(tag,int(t),symbol.encode("ascii"),*unit,digest,0)
    return h[:60]+struct.pack("<I",zlib.crc32(h[:60]+payload))+payload


def read(b):
    h=FRAME.unpack_from(b)
    if zlib.crc32(b[:60]+b[64:])!=h[-1]:
        raise ValueError("invalid checksum")
    return h,b[64:]


def pack(x,width):
    x=np.asarray(x)
    bits=np.concatenate([np.arange(w-1,-1,-1,dtype="u1") for w in width])
    cols=np.repeat(np.arange(len(width)),width)
    if (x<0).any() or (x>=(1<<np.array(width))).any():
        raise ValueError("integer does not fit")
    return np.packbits((x[:,cols]>>bits)&1,axis=None,bitorder="big").tobytes()


def unpack(payload,width):
    bits=np.unpackbits(np.frombuffer(payload,"u1"),bitorder="big").reshape(-1,sum(width))
    ends=np.cumsum((0,*width))
    return np.column_stack([bits[:,a:b]@(1<<np.arange(b-a-1,-1,-1,dtype="u1"))
                      for a,b in zip(ends,ends[1:])])


def encode(ids,t,symbol,unit,digest):
    n=len(ids[0])
    if n not in (3,4) or ids.shape!=(288,n) or (ids>=np.array(LIMIT[:n])).any():
        raise ValueError("one day required")
    return frame(b"QLI1" if n==3 else b"QLM1",t,symbol,unit,digest,pack(ids,WIDTH[:n]))


def decode(b,expected=None):
    h,payload=read(b)
    n={b"QLI1":3,b"QLM1":4}[h[0]]
    if len(payload)!=sum(WIDTH[:n])*36 or (expected is not None and expected!=h[-2]):
        raise ValueError("unexpected payload or vocabulary")
    x=unpack(payload,WIDTH[:n])
    if (x>=np.array(LIMIT[:n])).any():
        raise ValueError("out of vocabulary")
    return x
