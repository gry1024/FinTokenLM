"""Load the portable proof archive plus the separately recovered open issues."""
from pathlib import Path
import sys,os,json
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
FIELD=Path(os.environ.get("QL_FIELD",HERE.parent))
sys.path.insert(0,str(FIELD/"proof"))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD/"proof") / _sub)) if (Path(FIELD/"proof") / _sub).is_dir() else None
from read import load, Calendar
import numpy as np
from policy import SHORT


class Archive:
    def __init__(self,group,block=168):
        self.group=group
        meta,c=load(group)
        self.cal=cal=Calendar(meta,c,block)
        self.symbols=meta["assets"]
        self.t=np.unique(c["t"]).astype("i8")
        self.ix=(cal.row,c["asset"])
        def grid(x):
            z=np.full(cal.shape,np.nan)
            z[self.ix]=x
            return z
        self.p={k:grid(c["p__"+k]) for k in (*SHORT,"raw")}
        self.rv=grid(c["y"])
        self.target=grid(c["y"]>1)
        rows=json.loads((HERE/"records/pending.json").read_text())[group]
        for r in rows:
            i,j=np.searchsorted(self.t,r["t"]),r["asset"]
            assert self.t[i]==r["t"] and self.symbols[j]==r["symbol"]
            assert not np.isfinite(self.p["word"][i,j])
            for k in self.p:
                self.p[k][i,j]=r["p__"+k]
        self.active=np.isfinite(self.p["word"])
        self.settled=np.isfinite(self.rv)
        self.pending=self.active&~self.settled
        self.n=int(self.settled.sum())
        assert all(np.array_equal(np.isfinite(a),self.active) for a in self.p.values())
