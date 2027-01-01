"""Create one actual archive and compare reconstructed origin windows to frozen predictions."""
from common import FIELD,CACHE,NEW,OUT,CLOCK,START,utc,np,savecsv,savefile
from formats import frozen_inputs,model_tapes
from slice_day import Archive
from packet import decode
import argparse,subprocess,json,gzip,base64
from datetime import datetime,timezone


JS = """
const fs=require("fs");
require("./site/app/inference.js");
require("./site/app/packet.js");
require("./site/data/model.js");
(async()=>{
const runtime=QInfer.create(QModel);
const month=await QPacket.archive(new Uint8Array(fs.readFileSync(process.argv[1])));
let out=[];
for(const blob of JSON.parse(fs.readFileSync(0,'utf8'))){
    const expected=Buffer.from(blob,'base64');
    const t=expected.readUInt32LE(4);
    const packet=month.window(t);
    if(!Buffer.from(packet).equals(expected)) throw Error('reader window changed');
    const {tokens}=QPacket.unpack(packet);
    const f=runtime.forecast({tokens,t},{draws:0});
    out.push([t,f.arms.word.p,f.arms.base.p]);
}
console.log(JSON.stringify(out));
})().catch(e=>{console.error(e);process.exitCode=1;});
"""


def create(check):
    sym=NEW[0]
    b,u,ids,x,k,a,e=frozen_inputs(sym,True)
    frames=next(t for t in model_tapes(ids,x,k,a,e) if t.name=="word").batches(sym,u)
    OUT.mkdir(exist_ok=True)
    f=OUT/f"{sym}.qlm.gz"
    f.write_bytes(gzip.compress(b"".join(frames),compresslevel=6,mtime=0))
    tape=Archive(f)
    moment=utc("2026-12-15T12:00")
    for base,ext in ((False,"qlm"),(True,"qli")):
        (OUT/f"{sym}.{ext}").write_bytes(tape.window(moment,base))
    with np.load(CACHE/"src/language/score/blind.npz") as z:
        times,p,q,y=z["t"],z["word"][:,0],z["base"][:,0],z["y"][:,0]
    data=[]
    for ts in times:
        packet=tape.window(ts)
        data.append(base64.b64encode(packet).decode("ascii"))
        j=np.searchsorted(CLOCK,ts)
        for base in (False,True):
            if not np.array_equal(decode(tape.window(ts,base)),ids[j-287:j+1,:3 if base else 4]):
                raise ValueError("bad trailing 24h")
    print(sym,len(frames),f.stat().st_size,len(times),"matched",flush=True)
    if check:
        run=subprocess.run(["node","--single-threaded","-e",JS,str(f)],cwd=FIELD,
                           input=json.dumps(data),capture_output=True,text=True)
        if run.returncode:
            raise RuntimeError(run.stderr)
        out=np.array(json.loads(run.stdout))
        assert np.array_equal(times,out[:,0])
        rows=[]
        for i,ts in enumerate(times):
            wall=datetime.fromtimestamp(int(ts),timezone.utc)
            rows.append(dict(asset=sym,utc=wall.strftime("%Y-%m-%dT%H:%M"),word=float(p[i]),
                  base=float(q[i]),actual=float(y[i]),wasm_word=out[i,1],wasm_base=out[i,2]))
        savecsv("example.csv",rows)
        print(next(r for r in rows if r["utc"]=="2026-12-15T12:00"))
        report=dict(bytes=f.stat().st_size,origins=len(times))
        for j,(name,raw) in enumerate((("word",p),("base",q)),1):
            delta=np.abs(out[:,j]-raw)
            report[name]=dict(max=float(delta.max()),avg=float(delta.mean()),
                           changes=int(np.sum((raw>=.1)!=(out[:,j]>=.1))))
        savefile("example.json",report)
        print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--wasm",action="store_true")
    create(p.parse_args().wasm)
