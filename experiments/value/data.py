"""Create and load three passive execution profiles per ticket; no account compounding."""
from dispatch import ARMS,CACHE,ROOT,PERIODS,panel,names,np
from exchange import month_data
from pathlib import Path
import argparse,resource,hashlib,os

STORE=CACHE/"lab_value"
SAMPLES=("client","cohort","early")
VERSION=hashlib.sha256(b"".join((ROOT/p).read_bytes() for p in ("dispatch.py","exchange.py"))).hexdigest()[:10]


def periods(kind):
    return PERIODS if kind=="client" else panel.periods(kind)


def path(kind,m):
    return STORE/f"{kind}-{m}-{VERSION}.npz"


def save(kind):
    STORE.mkdir(exist_ok=True,parents=True)
    for m in periods(kind):
        loc=path(kind,m)
        if loc.exists():
            continue
        data=month_data(kind,m)
        tmp=loc.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f,**data)
        tmp.replace(loc)
        print(kind,m,len(data["t"]),np.sum(~data["complete"]),"pending",
              f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MiB",flush=True)


def load(kind):
    save(kind)
    keys={}
    for m in periods(kind):
        with np.load(path(kind,m)) as z:
            for k in z.files:
                keys.setdefault(k,[]).append(z[k])
    data={k:np.concatenate(values) for k,values in keys.items()}
    data["team"]=data["symbol"]%(len(names(kind))//16)
    return data


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("kind",choices=SAMPLES)
    save(cli.parse_args().kind)
