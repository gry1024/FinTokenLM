"""Ask six after-the-fact questions without altering any historical packet."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from proof.read import Calendar, holm
from meaning.latequery.questions import ARMS, GROUPS, HERE, NAMES, events, original, issue

FAMILIES = ("variance","activity","reversal")
BASELINES = ("mean","S","C","H","pooled")
PRIMARY = (("C","all"),("S","all"),("mean","all"),("pooled","all"),("C","order"))


def row_data(group):
    assets, t, index, ids = original(group)
    with np.load(HERE/(group+".npz")) as f:
        assert f["assets"].tolist() == assets
        assert np.array_equal(t,f["t"]) and np.array_equal(index,f["asset"])
        stats = f["stats"].astype("d")
        stats[f["edits"]] = f["exact"]
        counts = f["n"]
        positives = f["yes"]
        periods = f["periods"]
    y = events(stats).reshape(-1,3,2).astype("d")
    assert np.all(y.sum(2) <= 1.)
    month = t.astype("datetime64[s]").astype("datetime64[M]")
    forecasts = {k: np.empty_like(y) for k in ("W",*BASELINES)}
    for m,n,cross in zip(periods,counts,positives):
        on = month == np.datetime64(m)
        tab = issue(n,cross)
        if group == "blind":
            for k in ARMS:
                actual = np.fromfile(HERE/(k+".u16"),"<u2").reshape(32,6)
                np.testing.assert_array_equal(tab[k],actual)
                tab[k] = actual
        for j, k in enumerate(ARMS):
            forecasts[k][on] = tab[k][ids[on,j]].reshape(-1,3,2).astype("d")/10000
        totals = cross.sum(1).astype("d")
        assert np.all(totals == totals[:1]) and np.all(n.sum(1)==n[0].sum())
        freq = totals[0].reshape(3,2)
        forecasts["mean"][on] = np.rint(10000*freq/n[0].sum()) / 10000
        # Counterfactual reader knows W's aggregate forecast, but allocates
        # the two outcomes at their pooled, earlier training-period ratio.
        rate = freq/freq.sum(1,keepdims=True)
        forecasts["pooled"][on] = forecasts["W"][on].sum(2,keepdims=True)*rate
    return assets, t, index, ids, y, forecasts, stats


def diagnose(assets,t,index,ids,y,p,stats):
    # In each family pick the two largest directional contrasts from TRAINING.
    # Show all their December outcomes, plus first observed row, regardless of outcome.
    tab = np.fromfile(HERE/"W.u16","<u2").reshape(32,3,2).astype("d")/10000
    rows = []
    for j, family in enumerate(FAMILIES):
        contrast = tab[:, j, 0] - tab[:, j, 1]
        for label, code in (("A",contrast.argmax()), ("B",contrast.argmin())):
            ix = np.flatnonzero(ids[:,0] == code)
            record = dict(family=family, extreme=label, W=int(code), n=len(ix),
                          prob=tab[code,j].tolist(), yes=y[ix,j].sum(0).astype(int).tolist(),
                          first=None)
            if len(ix):
                a = ix[0]
                record["first"] = dict(utc=str(np.datetime64(int(t[a]),"s"))+"Z",
                                      symbol=assets[index[a]], stats=stats[a].tolist(),
                                      labels=y[a].reshape(-1).astype(int).tolist(),
                                      probability=p["W"][a].reshape(-1).tolist())
            rows.append(record)
    (HERE/"examples.json").write_text(json.dumps(rows,indent=1,allow_nan=False)+"\n")


def evaluate(group):
    assets,t,ix,ids,y,p,stats = row_data(group)
    if group == "blind":
        diagnose(assets,t,ix,ids,y,p,stats)
    meta = dict(n=len(t),assets=assets,hours=len(np.unique(t)))
    clock = Calendar(meta,dict(t=t,asset=ix,previous=np.zeros(len(t))),168)
    # Per-row average Brier = 1/4 (squared total error + squared directional error).
    err = {k:v-y for k,v in p.items()}
    both = {k: (v*v).mean(2) for k,v in err.items()}
    mass = {k: v.sum(2)**2/4 for k,v in err.items()}
    tilt = {k: ((v[:,:,0]-v[:,:,1])**2)/4 for k,v in err.items()}
    for name in both:
        np.testing.assert_allclose(both[name],mass[name]+tilt[name],atol=1.e-14)
    np.testing.assert_allclose(mass["W"],mass["pooled"],atol=1.e-14)
    splits = []
    details = []
    main = {}
    for family, columns in [("all",slice(3)),*((f,slice(j,j+1)) for j,f in enumerate(FAMILIES))]:
        for ref in BASELINES:
            changes = []
            for what, values in (("all",both),("mass",mass),("order",tilt)):
                if what=="mass" and ref=="pooled":
                    changes.append(0.)
                    continue
                a,b = [values[k][:,columns].mean(1) for k in ("W",ref)]
                r = clock.paired(a,b)
                week = r["blocks"]["168"]
                bounds = week["percent"]
                changes.append(r["absolute"])
                details.append(dict(
                    group=group, family=family, component=what, ref=ref, n=len(t), W=r["model"],
                    other=r["reference"], absolute=r["absolute"], low_abs=week["absolute"][0],
                    high_abs=week["absolute"][1], pct=r["percent"], low=bounds[0], high=bounds[1],
                    p=week["p"], market_wins=r["wins"], markets=r["assets"],
                    month_wins=sum(v>0 for v in r["monthly"]),months=len(r["monthly"]),
                    drop_low=r["loo"][0],drop_high=r["loo"][1],
                ))
                if family=="all" and (ref,what) in PRIMARY:
                    main[ref+"_"+what]=details[-1]
            splits.append(dict(group=group,family=family,ref=ref,
                               delta=changes[0],mass=changes[1],order=changes[2]))
    rows = []
    for j,name in enumerate(NAMES):
        a,b = divmod(j,2)
        rows.append(dict(
            group=group,task=name,n=len(y),yes=int(y[:,a,b].sum()),rate=y[:,a,b].mean(),
            **{arm:np.square(v[:,a,b]).mean() for arm,v in err.items()},
            **{arm+"_forecast":v[:,a,b].mean() for arm,v in p.items()},
        ))
    panel = dict(n=len(t),hours=meta["hours"],assets=assets,first=int(t[0]),last=int(t[-1]),
                 scores={k:v.mean() for k,v in both.items()},primary=main,
                 counts=y.sum(0).astype(int).tolist())
    print(group,len(t),panel["scores"],flush=True)
    for k,row in main.items():
        print(k,"gain, weekly 95% interval",np.round([row[a] for a in ("pct","low","high")],5),
              "assets",row["market_wins"],"of",row["markets"])
    return panel,details,splits,rows


def write_csv(file, rows):
    with (HERE/file).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def adjudicate(panels):
    out={}
    for ref,part in PRIMARY:
        name=ref+"_"+part
        rows=[panels[g]["primary"][name] for g in ("late","first")]
        out[name]=dict(p=max(a["p"] for a in rows),positive=all(a["low"]>0 for a in rows),
                       negative=all(a["high"]<0 for a in rows))
    for a,adj in zip(out.values(),holm([b["p"] for b in out.values()])):
        a.update(holm=adj,supported=bool(adj<.05 and a["positive"]))
    return out


def main():
    panels={}
    comparisons=[]
    contributions=[]
    tasks=[]
    for g in GROUPS:
        panels[g], d, s, r = evaluate(g)
        comparisons.extend(d)
        contributions.extend(s)
        tasks.extend(r)
    joint=adjudicate(panels)
    print("two panels",joint)
    write_csv("comparisons.csv",comparisons)
    write_csv("contributions.csv",contributions)
    write_csv("tasks.csv",tasks)
    body=dict(tasks=NAMES,panels=panels,joint=joint)
    (HERE/"summary.json").write_text(json.dumps(body,ensure_ascii=False,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
