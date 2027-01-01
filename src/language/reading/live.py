"""Check pointwise versus entire-path coverage using the sealed live forecast files."""
from pathlib import Path
import json, sys
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
import numpy as np
from engine.market import GATE, iso

ORIGINS = (1798711200,1798722000,1798725600,1798747200,1798754400,1798776000,1798783200)


def realized(folder):
    """Rebuild the twelve cumulative observations from 15-second closing prices."""
    marks,prices = [],[]
    for file in sorted((folder/"data").glob("*.npz")):
        with np.load(file) as packet:
            g = packet["g"]
        marks.append((g[0,:,0].astype("i8")+1)*15)
        prices.append(g[:,:,4].copy())
        if marks[-1][-1] >= ORIGINS[-1]+3900:
            break
    tt = np.concatenate(marks)
    x = np.concatenate(prices,axis=1)
    for t in ORIGINS:
        wanted = t+300+15*np.arange(241)
        pos = np.searchsorted(tt,wanted)
        assert np.array_equal(tt[pos],wanted)
        change = np.diff(np.log(x[:,pos]),axis=1)*1e4
        yield t,np.sqrt(np.cumsum(change**2,axis=1)[:,19::20])


def settle():
    folder = ROOT/"data/live"
    rows,examples = {},{}
    for t,actual in realized(folder):
        name = f"{t}.json"
        seal = json.loads((folder/"language"/"calls"/name).read_text())
        outcome = json.loads((folder/"actual"/name).read_text())
        assert seal["valid"] and seal["issued_ms"]<(t+300)*1000
        assert np.allclose(actual[:,-1],outcome["rv"],atol=1e-7)
        with np.load(folder/"language"/"pred"/f"{t}.npz") as f:
            assert f["assets"].tolist()==outcome["assets"]
            norm = f["units"]
            y = actual[:,-1]>norm*GATE
            for arm in ("word","base"):
                q = f[arm+"_ar_vol_q"].astype(float)*norm[:,None,None]
                low,top = q[:,:,0],q[:,:,-1]
                inside = (actual>=low)&(actual<=top)
                p = f[arm+"_ar_prob"].astype(float)
                direct = f[arm][:,50].astype(float)
                good = inside[:,-1]
                stays = inside.all(1)
                if arm=="word":
                    for kind,take in (("returned",good&~stays),("above",~good&(actual[:,-1]>top[:,-1]))):
                        if kind in examples or not np.any(take):
                            continue
                        j = int(np.flatnonzero(take)[0])
                        examples[kind] = dict(t=t,utc=iso(t),asset=outcome["assets"][j],
                            p=p[j],direct=direct[j],gate_bp=norm[j]*GATE,
                            actual=np.round(actual[j],4).tolist(),q05=np.round(low[j],4).tolist(),
                            q95=np.round(top[j],4).tolist())
                row = dict(t=t,utc=iso(t),n=len(y),hits=int(y.sum()),endpoint=int(good.sum()),
                           above=int((actual[:,-1]>top[:,-1]).sum()),through=int(stays.sum()),
                           pointwise=int(inside.sum()),ar_sq=((p-y)**2).sum(),
                           direct_sq=((direct-y)**2).sum())
                rows.setdefault(arm,[]).append(row)
    out = dict(examples=examples)
    for arm,v in rows.items():
        def count(key):
            return sum(r[key] for r in v)
        out[arm] = dict(n=count("n"),hits=count("hits"),endpoint=count("endpoint"),above=count("above"),
                        through=count("through"),pointwise=count("pointwise"),
                        ar=count("ar_sq")/count("n"),direct=count("direct_sq")/count("n"),hours=v)
    return out


if __name__=="__main__":
    print(json.dumps(settle(),indent=1))

