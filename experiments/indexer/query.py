"""Query an archive of QLM1 packets without NumPy, forecasts, or outcomes."""
from pathlib import Path
import argparse, csv, datetime as dt, gzip, json, math, struct, sys, zlib

ROOT=Path(__file__).resolve().parents[2]
DB=ROOT/"records"
HEADER=struct.Struct("<4sI20s3d8sI")
NAMES=["额集中","额分散","笔数集中","笔数分散","偏买","偏卖"]
ORDER="ABCDEF"
PAIRS=["AB","BA","CD","DC","EF","FE"]


def packets(path,book):
    """Return (name, first block start, count unit, list of four-lane symbols)."""
    raw=Path(path).read_bytes()
    if raw[:2]==b"\x1f\x8b":
        raw=gzip.decompress(raw)
    if not raw or len(raw)%748:
        raise ValueError("expected whole QLM1 days")
    values=[]
    for i in range(0,len(raw),748):
        row=raw[i:i+748]
        tag,t,symbol,_,_,un,digest,checksum=HEADER.unpack_from(row)
        if tag!=b"QLM1" or digest.hex()!=book or checksum!=zlib.crc32(row[:60]+row[64:]):
            raise ValueError("bad QLM1 day, checksum or vocabulary")
        if not i:
            name,start,count=symbol,t-86400,un
        elif (symbol,t,un)!=(name,start+(i//748+1)*86400,count):
            raise ValueError("market, time or scale changed inside the archive")
        for p in range(64,748,19):
            bits=int.from_bytes(row[p:p+19],"big")
            for k in range(7,-1,-1):
                x=bits>>(19*k)
                values.append(((x>>13)&63,(x>>9)&15,(x>>5)&15,x&31))
    return name.rstrip(b"\0").decode(),start,count,values


def build(records,coef):
    """Use the same number of features as the browser receiver."""
    name,start,u,ids=records
    weights=coef["weights"]
    offsets=coef["starts"]
    mag=max(0,min(15,math.floor(math.log2(u))))
    probabilities=[]
    cache={}
    for row in ids:
        i,p,d,w=row
        if row not in cache:
            a=max(1,min(23,mag+p-7)) if p else 0
            x=(0,i,p,d,mag,a,w)
            score=[weights[offsets[0]][k] for k in range(6)]
            for j,offset in enumerate(offsets[1:],1):
                for k,beta in enumerate(weights[offset+x[j]]):
                    score[k]+=beta
            prob=[]
            for j in (0,2,4):
                aa,bb=math.exp(score[j]),math.exp(score[j+1])
                den=1+aa+bb
                prob.extend((aa/den,bb/den))
            cache[row]=prob
        probabilities.append(cache[row])
    return name,start,probabilities


def episode(rows,i,j,gap):
    """Mass of paths with at least one pair; zero means no first event in range."""
    recent=[0.]*gap
    empty=1.
    matched=0.
    for row in rows:
        a,b=row[i],row[j]
        joint=a if i==j else (0. if i//2==j//2 else a*b)
        ne=1-a-b+joint
        survive=sum(recent)
        matched+=b*survive
        fresh=a*empty+(a-joint)*survive
        empty=(1-a)*empty+recent[-1]*ne
        recent=[fresh]+[r*ne for r in recent[:-1]]
    return matched


def search(table,phrase="AB",gap=6,take=10):
    asset,start,rows=table
    if not 1<=gap<=11 or len(phrase)!=2 or take<1:
        raise ValueError("need a two-letter query, a gap of 1..11 and positive take")
    i,j=(ORDER.index(k) for k in phrase)
    ranked=[(episode(rows[k:k+12],i,j,gap),start+k*300) for k in range(0,len(rows),12)]
    for pos,(score,t) in enumerate(sorted(ranked,key=lambda r:(-r[0],r[1]))[:take]):
        yield dict(asset=asset,rank=pos+1,start=t,utc=dt.datetime.fromtimestamp(t,dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                   query=phrase,max_minutes=gap*5,score=round(score,9))


def decode8(path):
    """One independently stored 0..26 fact per five-minute block, for review only."""
    marks=gzip.decompress(Path(path).read_bytes())
    return [[(v//z)%3==side for z in [1,3,9] for side in (1,2)] for v in marks]


def main():
    parser=argparse.ArgumentParser(description="在 QLM1 小时片段中查找先后出现的行为，仅用标准库")
    parser.add_argument("query",help="两个字母，"+"、".join(k+" "+v for k,v in zip(ORDER,NAMES)))
    parser.add_argument("files",nargs="+",type=Path,help=".qlm 或 .qlm.gz，按市场各一份")
    parser.add_argument("--max",type=int,default=30,choices=range(5,56,5),help="两端最多相隔多少分钟")
    parser.add_argument("--take",type=int,default=10,help="每个市场取几段")
    parser.add_argument("--no-word",action="store_true",help="用去词版的读法复核")
    parser.add_argument("--verify",action="store_true",help="只在排序后读取 12 月的核验答卷")
    args=parser.parse_args()
    f=json.loads((DB/"readers.json").read_text())
    out=None
    checked=matches=None
    for path in args.files:
        tab=build(packets(path,f["book"]),f["IPD" if args.no_word else "W"])
        result=list(search(tab,args.query,args.max//5,args.take))
        if args.verify:
            if checked is None:
                checked=decode8(DB/"truth.gz")
                matches=json.loads((DB/"truth.json").read_text())
            j=matches["assets"].index(tab[0])
            for row in result:
                h,rem=divmod(row["start"]-matches["start"],3600)
                if rem!=0 or not 0<=h<matches["hours"]:
                    raise ValueError("no audit record for this hour")
                off=(j*matches["hours"]+h)*12
                i,k=[ORDER.index(l) for l in args.query]
                row["found"]=int(episode(checked[off:off+12],i,k,args.max//5))
        for row in result:
            if out is None:
                out=csv.DictWriter(sys.stdout,fieldnames=list(row),lineterminator="\n")
                out.writeheader()
            out.writerow(row)


if __name__=="__main__":
    main()
