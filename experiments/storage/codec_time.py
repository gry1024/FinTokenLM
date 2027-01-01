"""Measure CPU to compress or reopen a whole market-month once. No model."""
from common import NEW,readcsv,savecsv,np,peak
from formats import frozen_inputs,model_tapes,bar_tapes,answers
from packet import read
import time,gzip

ARMS=("base","word","ratio","raw","barX32","barK32","candle","out32")
REPEAT=3


def elapsed(f,n):
    start=time.process_time_ns()
    for _ in range(n):
        val=f()
    return (time.process_time_ns()-start)/(n*1e6),val


def reopen(data,frame):
    # Match each alternative: open complete gzip and check all daily CRCs.
    b=gzip.decompress(data)
    for j in range(0,len(b),frame):
        read(b[j:j+frame])
    return b


def benchmark():
    target={(r["symbol"],r["arm"]):int(r["gzip_month"]) for r in readcsv("market_month.csv")}
    times=[]
    rng=np.random.default_rng(1919)
    for sym in NEW:
        b,u,ids,x,k,a,e=frozen_inputs(sym)
        streams={t.name:b"".join(t.batches(sym,u)) for t in
                 (*model_tapes(ids,x,k,a,e),*bar_tapes(b),*answers(sym)) if t.name in ARMS}
        for j in range(REPEAT):
            for key in rng.permutation(ARMS):
                data=streams[key]
                size=len(data)//30
                cm,blob=elapsed(lambda:gzip.compress(data,compresslevel=6,mtime=0),2)
                op,back=elapsed(lambda:reopen(blob,size),4)
                if data!=back or len(blob)!=target[sym,key]:
                    raise ValueError("unexpected packet bytes")
                times.append(dict(symbol=sym,arm=str(key),trial=j,compress=cm,reopen=op))
        print(sym,peak(),flush=True)
    savecsv("gzip_times.csv",times)
    rows=[]
    for key in ARMS:
        item=dict(arm=key)
        for v in ("compress","reopen"):
            q=np.quantile([r[v] for r in times if r["arm"]==key],[.25,.5,.75])
            item.update({v+"_q1":q[0],v:q[1],v+"_q3":q[2]})
        rows.append(item)
        print(key,*[round(t,3) for t in list(item.values())[1:]])
    savecsv("gzip.csv",rows)


if __name__=="__main__":
    benchmark()
