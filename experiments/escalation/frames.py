"""Optional packet measurement on the original archives. No new model fitting."""
import argparse,hashlib,json,struct,gzip
from collections import defaultdict
from prefix import HERE,FIELD,boundary,np,torch,panel,SEEDS
from panel import Archive
from policy import dispatch,delta_hours
from language.tape import prepare,anchor,clock
from language.model import Model,mix
from engine.codec import AT,predicted_cdf
from storage.packet import frame,read,WIDTH,pack

BARS=(0,1,3,4,5,6,11,12,13,14,15,21,22)
XDT=np.dtype([("x","<f2",(64,)),("vol","<f4")])
REQUEST=struct.Struct("<4s20sIHH")
DEST=HERE/"records"


def length(totals,message,fee):
    """The first bytes already distinguish a gzip member from the raw frame."""
    n=len(message)
    z=len(gzip.compress(message,compresslevel=6,mtime=0))
    totals[0]+=fee+n
    totals[1]+=fee+z
    totals[2]+=fee+min(n,z)


@torch.inference_mode()
def verify(group,m,lex,t,rows):
    reply=[]
    data={"x":torch.tensor(rows["x"].astype("f")[None]),"ids":None,
          "cal":torch.tensor(clock(t)[None])}
    ac=torch.tensor(anchor(rows["vol"].astype("d"))[None,-1])
    for seed in SEEDS:
        model=Model(lex,"raw")
        saved=panel.home(group)/"walk"/m/"sequence"/f"raw-{seed}.pt"
        model.load_state_dict(torch.load(saved,map_location="cpu",weights_only=True)["params"])
        model.eval()
        h,_=model.encoder(data)
        reply.append(mix(model.hour(h[:,-1]),ac,True).numpy())
    return float(predicted_cdf(np.stack(reply))[0,AT])


def packed_short(ids):
    # Twelve 19-bit items per incremental message. Reset padding for each hour.
    bits=np.concatenate([np.arange(w-1,-1,-1,dtype="u1") for w in WIDTH])
    cols=np.repeat(np.arange(len(WIDTH)),WIDTH)
    matrix=(ids[:,cols]>>bits)&1
    updates=np.packbits(matrix[288:].reshape(-1,12*sum(WIDTH)),axis=1)
    return [pack(ids[:288],WIDTH),*(row.tobytes() for row in updates)]


def account(group):
    c=Archive(group)
    route=dispatch(c.t,c.symbols,c.p["word"])
    all1=delta_hours(c.t,c.active)
    req1=delta_hours(c.t,route)
    all2=delta_hours(c.t,c.active,25)
    req2=delta_hours(c.t,route,25)
    board=json.loads((DEST/f"{group}-cases.json").read_text())
    inspect={(s["t"],s["example"]) for s in board}
    examples=[]
    totals=defaultdict(lambda:[0,0,0])
    updates=defaultdict(int)
    for month in np.unique(c.cal.month):
        m=str(month)
        lex=panel.lexicon(group,m)
        folder=panel.home(group)/"walk"/m/"sequence"
        book=(folder/"lexicon.npz").read_bytes()
        version=hashlib.sha256(book).digest()[:8]
        updates["vocabulary"]+=len(book)
        for arm in ("word","raw"):
            updates[arm]+=sum((folder/f"{arm}-{seed}.pt").stat().st_size for seed in SEEDS)
        for j,sym in enumerate(c.symbols):
            times=np.where((c.cal.month==month)&c.active[:,j])[0]
            if len(times)==0:
                continue
            b,t,u=boundary(group,sym,m)
            end=np.searchsorted(t,c.t[times])+1
            assert np.array_equal(t[end-1],c.t[times]) and (np.diff(end)==12).all()
            left=end[0]-360
            stop=end[-1]
            b,t,end=b[left:stop],t[left:stop],end-left
            x,k,a,ids=prepare(b,t,u)
            x,_,_,w,_=lex.encode(x,k)
            raw=np.empty(len(b),dtype=XDT)
            raw["x"],raw["vol"]=x,a[:,0]
            bars64=np.ascontiguousarray(b[:,BARS],dtype="<f8")
            bars32=bars64.astype("<f4")
            shorts=packed_short(np.column_stack([ids,w])[72:])
            cached=b""
            for idx,(i,z) in enumerate(zip(times,end)):
                stamp=int(c.t[i])
                length(totals["word"],frame(b"QW01",stamp,sym,u,version,shorts[idx]),0)
                for kind,dx,db in (("push",all1[i,j],all2[i,j]),("pull",req1[i,j],req2[i,j])):
                    if not dx:
                        continue
                    fee=REQUEST.size if kind=="pull" else 0
                    raw_message=frame(b"QX01",stamp,sym,u,version,raw[z-dx*12:z].tobytes())
                    length(totals[kind+"_x"],raw_message,fee)
                    for ident,tag,data in (("64",b"QB64",bars64),("32",b"QB32",bars32)):
                        msg=frame(tag,stamp,sym,u,version,data[z-db*12:z].tobytes())
                        length(totals[kind+"_"+ident],msg,fee)
                    if kind=="push":
                        continue
                    header,body=read(raw_message)
                    cached=(cached+body)[-XDT.itemsize*288:]
                    if (stamp,sym) in inspect:
                        restored=np.frombuffer(cached,dtype=XDT)
                        assert np.array_equal(restored,raw[z-288:z])
                        p=verify(group,m,lex,t[z-288:z],restored)
                        req=REQUEST.pack(b"REQ1",sym.encode("ascii"),stamp,int(dx)*12,1)
                        examples.append(dict(symbol=sym,t=stamp,rows=int(dx)*12,request=len(req),
                              response=len(raw_message),bytes=len(req+raw_message),
                              sha256=hashlib.sha256(req+raw_message).hexdigest(),
                              rebuilt_p=p,archived_p=float(c.p["raw"][i,j])))
        print(group,m,totals["pull_x"][0],flush=True)
    assert len(examples)==len(inspect)
    summary=json.loads((DEST/f"{group}.json").read_text())
    for tag,stats in [("push",summary["full"]),("pull",summary["queried"])]:
        for k,key in [("x","x_bytes"),("64","compact64"),("32","compact32")]:
            assert totals[tag+"_"+k][0]==stats[key]
    assert totals["word"][0]==summary["full"]["short19"]
    result={"updates":updates,"columns":["plain","gzip","smaller"],"traffic":totals,"checks":examples}
    (DEST/f"{group}-frames.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("group",nargs="+",choices=["client","cohort","early"])
    for g in args.parse_args().group:
        account(g)
