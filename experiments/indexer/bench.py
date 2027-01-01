"""One-thread CPU timing. Separate source, receiver and optional raw audits."""
from method import *
from storage.packet import unpack,WIDTH,read


def elapsed(fn,n):
    start=time.process_time_ns()
    for _ in range(n):
        out=fn()
    return (time.process_time_ns()-start)/1.e6/n,out


def open_existing(months):
    blocks=[]
    for packet in months:
        data=gzip.decompress(packet)
        text=[]
        for off in range(0,len(data),748):
            hdr,raw=read(data[off:off+748])
            if hdr[-2].hex()!=BOOK:
                raise ValueError("unknown vocabulary")
            text.append(raw)
        ids=unpack(b"".join(text),WIDTH)
        scale=np.full(len(ids),np.clip(math.floor(math.log2(hdr[5])),0,15),"u1")
        blocks.append(np.column_stack((ids[:,:3],scale,ids[:,3],scale,scale)))
    return np.stack(blocks)


def dedicated(y):
    # Exactly one five-bit lane in the transmission, not one byte per event.
    t=trit(y)
    return np.packbits((t[...,None]>>np.arange(4,-1,-1,dtype="u1"))&1).tobytes()


def existing_facts(p):
    bits=np.unpackbits(np.frombuffer(p,dtype="u1")).reshape(-1,5)
    return expand((bits@np.array([16,8,4,2,1],"u1")).reshape(len(NEW),720,12))


def direct(b,unit,key):
    i,j=map(ORDER.index,key)
    if i//2==j//2 and i//2<2:
        if i<2:
            valid=b[:,5]>=unit[:,1]
            peak=b[:,23]
        else:
            valid=b[:,4]>=unit[:,2]
            peak=b[:,19]/np.maximum(1,b[:,4])
        a=valid&(peak>=.6)
        c=valid&(peak<=.25)&(b[:,14]>=12)
    else:
        valid=b[:,5]>=unit[:,1]
        a=valid&(b[:,6]>=.5)
        c=valid&(b[:,6]<=-.5)
    return np.column_stack((a,c)).reshape(len(NEW),720,12,2)


def exact_take(bool_cells,key,gap):
    facts=exact(bool_cells,key,gap)
    return [np.nonzero(x)[0][:10] for x in facts]


def run():
    model=json.loads((DB/"base.json").read_text())
    docs={}
    def save_times(key,n,func):
        times=[]
        for _ in range(n):
            cost,out=elapsed(func,1)
            times.append(cost)
        q=np.quantile(times,[.25,.5,.75])
        docs[key]=dict(operation=key,repeats=n,cpu25_ms=round(q[0],3),cpu_ms=round(q[1],3),cpu75_ms=round(q[2],3))
        print(key,docs[key]["cpu_ms"],flush=True)
        return out
    # Files already warm on local machine. Downstream work timed on in-memory arrays.
    months=save_times("qlm_read",7,lambda:[(SAMPLE/(s+".qlm.gz")).read_bytes() for s in NEW])
    raw=save_times("blocks_read",5,lambda:[series(s,"blind") for s in NEW])
    x=save_times("qlm_decode",7,lambda:open_existing(months))
    d=Lexicon().d
    save_times("issue_IPD",7,lambda:[ipd(b,u) for b,t,u in raw])
    w=save_times("issue_W_extra",3,lambda:[auxiliary(b,u,d,"W") for b,t,u in raw])
    a=save_times("issue_shape_extra",3,lambda:[auxiliary(b,u,d,"shape") for b,t,u in raw])
    h=save_times("issue_manual_extra",7,lambda:[baseline(b,u) for b,t,u in raw])
    assert np.array_equal(np.stack(w),x[:,:,4])
    x[:,:,5],x[:,:,6]=a,h
    y=save_times("facts_from_blocks",7,lambda:np.stack([truth(b,u) for b,t,u in raw]))
    p=save_times("issue_5bit_pack",7,lambda:dedicated(y))
    fact=save_times("facts_decode_5bit",7,lambda:existing_facts(p))
    assert np.array_equal(fact.reshape(y.shape),y)
    indices={}
    for method in ("W","IPD","shape","manual"):
        indices[method]=save_times("index_"+method,5,lambda:project_index(x,model[method],method))
    b=np.concatenate([r[0] for r in raw])
    unit=np.repeat(np.stack([r[2] for r in raw]),8640,axis=0)
    qs=[(k,r) for r in range(1,12) for k in PAIRS]
    items=qs*3
    for method in ("W","IPD","shape","manual","direct","exact"):
        seq=iter(items)
        def take():
            k,r=next(seq)
            if method=="direct":
                cell=direct(b,unit,k)
                return exact_take(cell,"AB" if k[0]<k[1] else "BA",r)
            if method=="exact":
                return exact_take(fact,k,r)
            return rank(order(indices[method],k,r))[:,:10]
        save_times("change_"+method,len(items),take)
    save_times("all_66_exact",3,lambda:{q:exact_take(fact,*q) for q in qs})
    save_times("all_66_W",3,lambda:{q:rank(order(indices["W"],*q))[:,:10] for q in qs})
    sheet("bench.csv",list(docs.values()))
    print("peak RSS MiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    run()
