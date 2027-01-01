"""Single-thread in-memory CPU replay of a previously trained next-hour model."""
from common import CACHE,LEX,DAYS,NEW,CLOCK,SEEDS,np,savecsv,savefile,peak,Path
from formats import frozen_inputs,model_tapes,bar_tapes,answers,STAMP,SRC_X,SRC_K,spec
from packet import decode,read,unpack,pack,frame,WIDTH
from language.tape import raw_features,elementary,anchor,clock
from language.lexicon import Lexicon,project
from engine.codec import assign,predicted_cdf
from context import levels
import time,gc,platform

# Fixed middle day, and 3 markets spread across the original roster. One
# preceding file holds context. Origins are 01:00 to 00:00 inclusive.
MARKETS=(NEW[0],NEW[8],NEW[-1])
DAYNO=15
RANGE=slice(DAYNO-2,DAYNO)
ROWS=slice(288*(DAYNO-2),288*DAYNO)
ORIGIN=288+np.arange(11,288,12)
WINDOW=ORIGIN[:,None]+np.arange(-287,1)
ARMS=("base","word","ratio","raw","candle","barX32","barK32","out32")
STEPS=6
BLOCK=6
KIND={"barX32":"raw","barK32":"candle"}
TICKS=clock(CLOCK[ROWS])


def elapsed(f,n=1):
    t0=time.process_time_ns()
    for i in range(n):
        ans=f()
    return (time.process_time_ns()-t0)/1e6/n,ans


def continuous(b,u,lex,k):
    x=raw_features(b,u,k)[0]
    name="k" if k else "x"
    return ((x-lex.d[name+"mean"])/lex.d[name+"sd"]).clip(-5,5).astype("<f2")


def producer(b,u,lex,controls,name):
    # Starting at already closed five-minute blocks. No pricing of tape acquisition.
    d=lex.d
    if name in ("barX32","barK32"):
        sel=SRC_X if name=="barX32" else SRC_K
        return np.ascontiguousarray(b[:,sel],dtype="<f4")
    if name in ("raw","candle"):
        k=name=="candle"
        return continuous(b,u,lex,k),(b[:,3 if k else 11]/u[0]).astype("<f4")
    ids=elementary(b[:,11]/u[0],b[:,0]/u[0],b[:,4]/u[2],b[:,12]/u[0])
    if name=="base":
        return ids
    x=raw_features(b,u,False)[0]
    if name=="word":
        a=((x-d["xmean"])/d["xsd"]).clip(-5.,5.)
        z=((project(a,d)-d["center"])*d["factor"]).astype("f")
        code=assign(z,d["book"]).astype("u1")
    else:
        code=levels.infer(controls,x)[0]
    return np.column_stack((ids,code))


def send(tape,u,sym):
    # One packet, no round-trip verification charged to the encoder.
    at=slice(288*(DAYNO-1),288*DAYNO)
    fields=[x[at] for x in tape.cols]
    if tape.width:
        body=pack(np.column_stack(fields),tape.width)
    elif tape.name in ("raw","candle"):
        body=np.column_stack(fields[:-1]).tobytes()+fields[-1].tobytes()
    else:
        body=np.column_stack(fields).tobytes()
    return frame(tape.tag,CLOCK[at][-1],sym,u,STAMP,body)


def receive(frames,u,lex,name):
    if name=="out32":
        return np.frombuffer(read(frames[-1])[1],"<f4")
    if name in ("word","base","ratio"):
        if name=="ratio":
            ids=np.vstack([unpack(read(f)[1],WIDTH) for f in frames])
        else:
            ids=np.vstack([decode(f,STAMP) for f in frames])
        ac=anchor(lex.amp[ids[:,0]])
        return ids,None,ac
    k=name in ("candle","barK32")
    if name in KIND:
        ix=SRC_K if k else SRC_X
        b=np.zeros((576,25))
        wire=b"".join(read(f)[1] for f in frames)
        b[:,ix]=np.frombuffer(wire,"<f4").reshape(576,-1)
        x=continuous(b,u,lex,k)
        v=(b[:,3 if k else 11]/u[0]).astype("<f4")
    else:
        data=[read(f)[1] for f in frames]
        x=np.vstack([np.frombuffer(f,"<f2",count=288*64).reshape(288,64) for f in data])
        v=np.concatenate([np.frombuffer(f,"<f4",offset=288*128) for f in data])
    return None,x,anchor(v.astype("d"))


def models(name,lex):
    from language.model import Model
    out=[]
    for seed in SEEDS:
        path=(CACHE/f"same_price/blind/ratio-{seed}.pt" if name=="ratio" else
              LEX.with_name(f"{name}-{seed}.pt"))
        arm="word" if name=="ratio" else name
        net=Model(lex,arm)
        # Inference uses the stored fourth ID in both cases. ratio's learned
        # code is routed into that slot and its frozen book lives in the checkpoint.
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["params"])
        out.append(net.eval())
    return out


def replay(nets,inputs):
    from language.model import mix
    ids,x,sc=inputs
    result=[]
    with torch.inference_mode():
        for block in np.split(WINDOW,len(WINDOW)//BLOCK):
            obs=dict(cal=torch.from_numpy(TICKS[block]),ids=None)
            if ids is not None:
                obs["ids"]=torch.from_numpy(ids[block].astype("i8"))
            else:
                obs[nets[0].xkey]=torch.from_numpy(x[block])
            scale=torch.from_numpy(sc[block[:,-1]])
            parts=[]
            for net in nets:
                h,_=net.encoder(obs)
                p=mix(net.hour(h[:,-1]),scale,True)
                parts.append(p.numpy())
            result.append(predicted_cdf(np.stack(parts),grid=np.array([1.]))[:,0])
    return np.concatenate(result)


def reference(name,sym):
    path=CACHE/("same_price/blind/client.npz" if name=="ratio" else "src/language/score/blind.npz")
    with np.load(path) as z:
        t=CLOCK[ROWS][ORIGIN]
        ix=np.searchsorted(z["t"],t)
        assert np.array_equal(z["t"][ix],t)
        return z["p__ratio" if name=="ratio" else name][ix,NEW.index(sym)]


def trials(sym,lex):
    b,u,ids,x,k,a,e=frozen_inputs(sym)
    controls=spec("ratio")
    # Build each format once. Only the files and public codebook enter the receiver.
    tapes={s.name:s for s in (*model_tapes(ids,x,k,a,e),*answers(sym),
        *bar_tapes(b)) if s.name in ARMS}
    frames={key:t.batches(sym,u)[RANGE] for key,t in tapes.items()}
    del x,k,a,e,ids
    gc.collect()
    expected={key:reference(key,sym) for key in ("base","word","ratio","raw","candle")}
    loaded={}; init={}
    for key in expected:
        init[key],loaded[key]=elapsed(lambda:models(key,lex))
    warm=receive(frames["word"],u,lex,"word")
    replay(loaded["word"],warm)
    rng=np.random.default_rng(748+NEW.index(sym))
    for trial in range(-1,STEPS):
        for key in rng.permutation(ARMS):
            key=str(key)
            model=KIND.get(key,key)
            files=frames[key]
            build=None; bundle=None
            if key!="out32":
                runtime,_=elapsed(lambda:producer(b,u,lex,controls,key),2)
                build=runtime/DAYS
                bundle,check=elapsed(lambda:send(tapes[key],u,sym),12)
                if check!=files[-1]:
                    raise ValueError("daily bytes differ")
            ms,obs=elapsed(lambda:receive(files,u,lex,key),10)
            if key=="out32":
                run=0.
                p=obs
            else:
                run,p=elapsed(lambda:replay(loaded[model],obs))
            if trial<0:
                continue
            target=expected["word" if key=="out32" else model]
            error=np.abs(target-p)
            yield dict(symbol=sym,trial=trial,arm=key,origins=len(p),
                loaded_bytes=sum(map(len,files)) if key!="out32" else len(files[-1]),
                features_ms=build,pack_ms=bundle,model_load_ms=init.get(model,0),open_ms=ms,
                forward_ms=run,receiver_ms=ms+run,max_error=error.max(),avg_error=error.mean(),
                flips=int(((target>=.1)!=(p>=.1)).sum()))


def main():
    global torch
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    lex=Lexicon(); obs=[]
    for sym in MARKETS:
        print("start",sym,peak(),flush=True)
        for row in trials(sym,lex):
            obs.append(row)
            if row["trial"]==0:
                print(sym,row["arm"],round(row["receiver_ms"],3),row["max_error"],peak(),flush=True)
    savecsv("timing.csv",obs)
    stats=[]
    for k in ARMS:
        part=[r for r in obs if r["arm"]==k]
        med=lambda n:float(np.median([r[n] for r in part]))
        q=np.quantile([r["receiver_ms"] for r in part],[.25,.5,.75])
        row=dict(arm=k,features=None if k=="out32" else med("features_ms"),pack=None if k=="out32" else med("pack_ms"),load=med("model_load_ms"),
            receive=med("open_ms"),forward=med("forward_ms"),q1=q[0],total=q[1],q3=q[2],
            max_error=max(r["max_error"] for r in part),
            flips=sum(r["flips"] for r in part if r["trial"]==0))
        stats.append(row)
        print(k,*[round(v,5) if v is not None else None for v in list(row.values())[1:]])
    savecsv("speed.csv",stats)
    cpu=next((x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
               if x.startswith("model name")),platform.processor())
    savefile("machine.json",dict(cpu=cpu,python=platform.python_version(),numpy=np.__version__,
        torch=str(torch.__version__),threads=torch.get_num_threads(),markets=MARKETS,
        day=DAYNO,trials=STEPS,batch=BLOCK,peak=peak()))


if __name__=="__main__":
    main()
