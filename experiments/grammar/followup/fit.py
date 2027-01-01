"""Add only last-W + IPD to the historical brief reader. All original forecasts stay fixed."""

import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None

import numpy as np
from scipy.special import expit
from cohort import panel
from engine.market import BASE, CACHE
from grammar import brief, compact, trajectory


def replay(g, m):
    dest = panel.store(g)/m
    lex, spec = panel.lexicon(g,m), panel.specs(g,m)
    lo, hi = panel.date(m,-2), panel.date(m)
    with np.load(dest/"brief.npz") as f:
        old = dict(f)
    book = {k[6:]:v for k,v in old.items() if k.startswith("book__")}
    train, cuts = compact.gather(((j, brief.source(g,m,s),lo,hi) for j,s in enumerate(BASE)),lex,spec)
    assert all(np.array_equal(v, old["cuts__"+k]) for k,v in cuts.items())
    test = brief.destination(g,m,lex,spec,cuts)
    assert train["t"].max()+3900 <= test["t"].min()
    cell = np.searchsorted(old["t"], test["t"]), test["j"]
    assert np.array_equal(old["outcome"][cell], test["y"])
    a, norm = compact.design(train,book,"w","bag")
    b, _ = compact.design(test,book,"w","bag",norm)
    old_beta = old["weights__brief__w_bag"]
    saved_bag = old["p__w_bag"][cell]
    delta = np.max(abs(expit(b @ old_beta[:-1]+old_beta[-1]) - saved_bag))
    assert delta < 1e-10
    # R, H, their interaction, last, counts of the 11 earlier W, nine IPD
    # summaries and two centers of mass. Delete only the 32 earlier counts.
    split = 32+32+1024+32
    assert a.shape[1] == split+32+11
    cols = np.r_[0:split, split+32:a.shape[1]]
    beta = trajectory.fit(a[:,cols], train["y"])
    last = np.full_like(old["outcome"], np.nan)
    last[cell] = expit(b[:,cols] @ beta[:-1]+beta[-1])
    y = old["outcome"]
    assert np.array_equal(np.isfinite(last), np.isfinite(y))
    data = dict(t=old["t"].astype("u4"), n=np.isfinite(y).sum(1).astype("u1"))
    def loss(p):
        assert np.array_equal(np.isfinite(p), np.isfinite(y))
        return np.nansum((p-y)**2,axis=1)
    data["last"] = loss(last)
    for k in ("ipd","bag","slope","shuffle"):
        data[k] = loss(old["p__w_"+k])
    with np.load(dest/"slope.npz") as z:
        assert np.array_equal(z["outcome"],y,equal_nan=True)
        for k in ("last","bag","slope","shuffle"):
            data["low_"+k] = loss(z["p__w_"+k])
    with np.load(CACHE/"ordered"/g/(m+".npz")) as z:
        assert np.array_equal(z["y"],y,equal_nan=True)
        for k in ("next","bag","positions"):
            data["order_"+k] = loss(z["p__w__"+k])
        data["order_random"] = np.mean([loss(z[f"p__w__random{s}"]) for s in (47,131,509)],axis=0)
    return data,delta


if __name__ == "__main__":
    archive = {}
    for g in ("cohort", "early"):
        months = []
        for m in panel.periods(g):
            start = time.monotonic()
            data, delta = replay(g,m)
            print(g,m,len(data["t"]),int(data["n"].sum()),"bag mismatch",delta,
                  round(time.monotonic()-start,2),"s",flush=True)
            months.append(data)
        for k in months[0]:
            archive[g+"__"+k] = np.concatenate([d[k] for d in months])
    np.savez_compressed(HERE/"hourly.npz",**archive)
