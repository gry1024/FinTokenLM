"""Read a completed 16-market reference month and apply frozen tables offline.

    from language.reading.freeze import load, apply
    rows = apply(load(), reader.forecast(tape))

No earlier forecast or decision is overwritten. All limits are in basis points.
"""
from pathlib import Path
import json,sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
import numpy as np
from engine.market import GATE,utc,BASE
from language.reading import ranks

DAY = utc("2026-12-31")
GRID = np.r_[np.arange(0,201,2)/100.,np.arange(210,401,10)/100.,
             4.25,4.5,5.,6.,7.,8.,10.,12.,16.,24.,32.]


def fit(file=HERE/"december.npz"):
    with np.load(file) as f:
        assets = f["assets"].tolist()
        units = f["units"]
        when = f["t"].astype("i8")
        n = len(assets)
        t = np.repeat(when,n)
        a = np.tile(np.arange(n),len(when))
        high = f["previous"].ravel()>1
        assert np.array_equal(when,np.arange(DAY-ranks.WINDOW*86400,DAY-3899,3600))
        tables = {key:ranks.today(DAY,t,a,high,f[key].ravel(),n).tolist()
                  for key in ("word","base","direct")}
    return dict(cutoff=DAY,first=int(when[0]),last=int(when[-1]),origins=len(when),
                n=len(t),assets=assets,gate_bp=(units*GATE).tolist(),
                levels=ranks.LEVELS.tolist(),tables=tables)


def load(path=HERE/"frozen.json"):
    return json.loads(Path(path).read_text(encoding="utf8"))


def apply(table, pack):
    """Return one dict per market, in the same order as the pack."""
    t = int(pack["origin"])
    if t<table["cutoff"]:
        raise ValueError("reference period not complete")
    names = [str(x) for x in pack["assets"]]
    indices = np.array([table["assets"].index(a) for a in names])
    units = np.asarray(pack["units"],dtype="d")
    gate = units*GATE
    if not np.allclose(gate,np.asarray(table["gate_bp"])[indices],rtol=1e-6):
        raise ValueError("different market scales")
    past = np.linalg.norm(pack["state"][:,-12:,0].astype("d"),axis=1)/GATE
    active = (past>1).astype(int)
    rows = [dict(t=t,asset=a,previous=float(v),gate_bp=float(g))
            for a,v,g in zip(names,past,gate)]
    for key,coef in table["tables"].items():
        cdf = np.asarray(coef)[indices,active]
        if key=="direct":
            law = np.asarray(pack["word"],dtype="d")
            p = law[:,50]
            def estimate(q):
                return GRID[(law[:,None,:]>1-q[...,None]).sum(2)]*gate[:,None]
        else:
            x = np.asarray(pack[key+"_ar_samples"][:,:,0],dtype="d")*units[:,None]
            p = (x>gate[:,None]).mean(1)
            def estimate(q):
                return ranks.intervals(x,q)
        prob,grades = ranks.read(cdf,p)
        levels = np.broadcast_to(np.array(table["levels"]),grades.shape)
        before,after = estimate(levels),estimate(grades)
        for i,row in enumerate(rows):
            row[key] = dict(p=float(p[i]),p_adj=float(prob[i]),band=before[i].tolist(),
                            adj=after[i].tolist(),ranks=grades[i].tolist())
    return rows


def issued(table):
    folder = ROOT/"data/live"
    rows = []
    for file in sorted((folder/"language"/"calls").glob("*.json")):
        record = json.loads(file.read_text())
        if not record["valid"]:
            continue
        with np.load(folder/"language"/"pred"/(file.stem+".npz")) as pack:
            batch = apply(table,pack)
        outcome = json.loads((folder/"actual"/file.name).read_text())
        for item,a,y in zip(batch,outcome["assets"],outcome["rv"]):
            assert item["asset"]==a
            item["y_bp"] = y
            rows.append(item)
    return dict(cutoff=table["cutoff"],levels=table["levels"],rows=rows)


if __name__=="__main__":
    table = fit()
    view = issued(table)
    if "--emit" in sys.argv:
        for file,data in (("frozen",table),("issued",view)):
            (HERE/(file+".json")).write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")
    print(table["assets"], table["origins"], "origins",table["n"], "fits,",
          len(view["rows"]), "retrospective overlays")
    btc = next(r for r in view["rows"] if r["asset"]=="BTC")
    print(json.dumps(btc,indent=2))

