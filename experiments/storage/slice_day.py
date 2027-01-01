"""Re-window an archive without the publisher, a model, or any other packages."""
import argparse,gzip,struct,zlib
from pathlib import Path
from datetime import datetime,timezone

FRAME=struct.Struct("<4sI20s3d8sI")


class Archive:
    def __init__(self,file):
        b=Path(file).read_bytes()
        if b[:2]==b"\x1f\x8b":
            b=gzip.decompress(b)
        if not b or len(b)%748:
            raise ValueError("expected consecutive 748-byte daily packets")
        self.header=FRAME.unpack_from(b)
        self.start=self.header[1]-86400
        self.payload=[]
        for i in range(0,len(b),748):
            raw=b[i:i+748]
            h=FRAME.unpack_from(raw)
            if h[0]!=b"QLM1" or h[1]!=self.start+86400*(i//748+1) or h[2:-1]!=self.header[2:-1]:
                raise ValueError("daily interval, scale or vocabulary changed")
            if zlib.crc32(raw[:60]+raw[64:])!=h[-1]:
                raise ValueError("bad packet checksum")
            self.payload.append(raw[64:])

    def window(self,t,base=False):
        n,rem=divmod(int(t)-self.start,300)
        if rem or n<300 or n>len(self.payload)*288:
            raise ValueError("choose an available five-minute close with 24h of history plus 1h for feature warm-up")
        day,skip=divmod(n-288,288)
        raw=b"".join(self.payload[day:day+2])
        # Keep exactly 288 rows, including the row that ends at t.
        x=int.from_bytes(raw,"big")>>(8*len(raw)-(skip+288)*19)
        x&=(1<<(19*288))-1
        if base:
            y=0
            for i in reversed(range(288)):
                y=(y<<14)|((x>>(19*i+5))&16383)
            body=y.to_bytes(504,"big")
        else:
            body=x.to_bytes(684,"big")
        h=FRAME.pack(b"QLI1" if base else b"QLM1",int(t),*self.header[2:-1],0)[:60]
        return h+struct.pack("<I",zlib.crc32(h+body))+body


if __name__=="__main__":
    p=argparse.ArgumentParser(description="Extract one trailing 24h from an offline market archive.")
    p.add_argument("archive",type=Path)
    p.add_argument("utc",help="ISO timestamp in UTC, e.g. 2026-12-15T12:00")
    p.add_argument("output",type=Path)
    p.add_argument("--base",action="store_true",help="only I/P/D")
    a=p.parse_args()
    wall=datetime.fromisoformat(a.utc)
    if wall.tzinfo is None:
        wall=wall.replace(tzinfo=timezone.utc)
    if wall.microsecond:
        p.error("need a five-minute boundary")
    tape=Archive(a.archive)
    data=tape.window(int(wall.timestamp()),base=a.base)
    a.output.write_bytes(data)
    print(len(data),"bytes",a.output)
