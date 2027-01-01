"""Real encodes of all 480 trading days. Compression is per-symbol, never per forecast."""
from common import DAYS,NEW,np,savecsv,peak
from formats import frozen_inputs,model_tapes,sources,answers,upstream
import pyarrow as pa
import pyarrow.parquet as pq
import gzip,io,zipfile,hashlib
from itertools import chain

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
codec=pa.Codec("zstd",compression_level=3)

def columns(cols,headers):
    out=[headers]
    for x in cols:
        raw=np.ascontiguousarray(x).view("u1").reshape(len(x),-1)
        out.append(raw.T.tobytes())
    return b"".join(out)


def parquet(cols,headers):
    # These materialize as separate primitive columns. Keep all daily headers.
    names=[f"v{i}" for i in range(len(cols))]
    vals={k:np.ascontiguousarray(x) for k,x in zip(names,cols)}
    tab=pa.table(vals).replace_schema_metadata({b"headers":headers})
    buf=pa.BufferOutputStream()
    use=[k for k,v in vals.items() if len(np.unique(v))<=len(v)//4]
    pq.write_table(tab,buf,compression="zstd",compression_level=3,use_dictionary=use,
                   write_statistics=False,row_group_size=len(tab))
    return buf.tell()


def monthly(tape,u,sym):
    daily=tape.batches(sym,u)
    arr=b"".join(daily)
    head=b"".join(x[:64] for x in daily)
    lanes=columns(tape.cols,head)
    gz=lambda x:len(gzip.compress(x,compresslevel=6,mtime=0))
    size=lambda x:len(codec.compress(x))
    z=io.BytesIO()
    with zipfile.ZipFile(z,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as f:
        f.writestr("tape",arr)
    return dict(symbol=sym,arm=tape.name,days=DAYS,frame=len(daily[0]),
        plain=len(arr),gzip_day=sum(map(gz,daily)),gzip_month=gz(arr),zip_month=z.tell(),
        zstd_frame=size(arr),zstd_column=size(lanes),parquet=parquet(tape.cols,head),
        sha256=hashlib.sha256(arr).hexdigest())


def compress():
    obs=[]; ziprows=[]
    for sym in NEW:
        b,u,ids,x,k,a,e=frozen_inputs(sym,True)
        m,h=upstream(sym)
        ziprows.extend(h)
        for s in chain(model_tapes(ids,x,k,a,e),answers(sym),sources(b,m)):
            obs.append(monthly(s,u,sym))
        print(sym,peak(),flush=True)
    savecsv("archive.csv",ziprows)
    savecsv("market_month.csv",obs)
    out=[]
    for arm in dict.fromkeys(r["arm"] for r in obs):
        part=[r for r in obs if r["arm"]==arm]
        n=sum(r["days"] for r in part)
        keys=("plain","gzip_day","gzip_month","zip_month","zstd_frame","zstd_column","parquet")
        body={k:sum(q[k] for q in part)/n for k in keys}
        out.append(dict(arm=arm,days=n,**body))
        print(arm,*[round(x,1) for x in body.values()])
    savecsv("sizes.csv",out)
    print("upstream",*[sum(q[k] for q in ziprows)/len(ziprows) for k in ("zip1s","zip1m","npz15")])


if __name__=="__main__":
    compress()
