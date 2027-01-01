"""Only receiver counts are learned. Original encoders and historical packet IDs are untouched."""
from __future__ import annotations

import base64
import os
import json
import resource
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.fields import series
from engine.market import SOURCE, BASE
from engine.codec import assign
from cohort import panel
from language.lexicon import Lexicon
from meaning.revision.learn import source, design, old_prob, ORIGIN
from meaning.read import DATA, OFFSETS
from meaning.latequery.questions import (
    ARMS, GROUPS, HERE, NAMES, REVISIONS, TEXT, events, original, issue,
)


def future(b, t, u, j):
    # Bars ending at +10 through +35 and +40 through +65.
    assert np.all(t[j+13] == t[j]+3900)
    ix = j[:, None, None] + np.arange(2,14).reshape(1, 2, 6)
    var = np.square(b[ix,11]).sum(2)
    count = b[ix,4].astype("i8").sum(2)
    movement = b[ix,0].sum(2)/u[0]
    return np.column_stack([var, count, movement])


def old_counts(group, month):
    if group == "blind":
        with np.load(DATA / "fit-december.npz") as f, np.load(HERE.parent / "challenge/december.npz") as q:
            return np.vstack([*(f["gram"][0, i:i+32] for i in OFFSETS[3:5]), q["pairs"][0,:,:,0]])
    with np.load(REVISIONS / "fit" / (month+".npz")) as f:
        return f["n"][[f["fields"].tolist().index(k) for k in ARMS]]


def training(group, month):
    lex = Lexicon() if group == "blind" else panel.lexicon(ORIGIN[group],month)
    begin, end = panel.date(month,-2), panel.date(month)
    count = np.zeros((len(ARMS),32), "i4")
    yes = np.zeros((*count.shape,6), "i4")
    for sym in (SOURCE if group == "blind" else BASE):
        b,t,u = series(sym) if group == "blind" else source(group,month,sym)
        j = np.flatnonzero((t >= begin) & (t+3900 <= end))
        assert t[j[0]] == begin and t[j[-1]+13] == end
        x,hand = design(b,t,u,j)
        z,p = old_prob(x,lex)
        w = assign((p-lex.d["center"])*lex.d["factor"],lex.d["book"])
        s = assign(z,lex.d["shape"])
        ids = np.column_stack([w,s,hand])
        y = events(future(b,t,u,j))
        for k, token in enumerate(ids.T):
            count[k] += np.bincount(token,minlength=32).astype("i4")
            for task, result in enumerate(y.T):
                yes[k,:,task] += np.bincount(token,result,minlength=32).astype("i4")
    np.testing.assert_array_equal(count,old_counts(group,month))
    return count,yes


def release(n, yes):
    tables = issue(n,yes)
    buf = tables["W"].tobytes()
    assert len(buf) == 384
    doc = dict(names=NAMES, descriptions=TEXT,
               convention="起报后先留 5 分钟，再将一小时分成两段。折返门槛为该币 8 月五分钟波动单位乘 √6，按基点对数收益判断。相等记为否。",
               total=int(n[0].sum()), freq=n[0].tolist(),
               prior=np.rint(10000*yes[0].sum(0)/n[0].sum()).astype(int).tolist(),
               values=base64.b64encode(buf).decode("ascii"))
    # The four fixed receivers are used in a live trial. Verify, never replace.
    for k,val in tables.items():
        assert (HERE/(k+".u16")).read_bytes()==val.tobytes()
    assert json.loads((HERE/"reader.json").read_text(encoding="utf-8")) == doc


def build(group):
    assets, stamp, index, _ = original(group)
    periods = stamp.astype("datetime64[s]").astype("datetime64[M]")
    months = np.unique(periods).astype("U")
    counts, frequencies = [], []
    answers = np.zeros((len(stamp),6), "d")
    for m in months:
        n, yes = training(group,m)
        counts.append(n)
        frequencies.append(yes)
        if group == "blind":
            release(n,yes)
        use = periods == np.datetime64(m)
        for i,symbol in enumerate(assets):
            rows = np.flatnonzero(use & (index == i))
            if not len(rows):
                continue
            if group == "blind":
                data = series(symbol,"blind")
                ix = np.searchsorted(data[1], stamp[rows])
            else:
                data,ix,h = panel.retrieve("revision-"+group,symbol,m)
                np.testing.assert_array_equal(stamp[rows],h)
            np.testing.assert_array_equal(data[1][ix],stamp[rows])
            answers[rows] = future(*data,ix)
        print(group,m,int(use.sum()),"fit",n[0].sum(),"max MiB",
              resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
    compact = answers.astype("f")
    edits = np.flatnonzero(np.any(events(compact) != events(answers),axis=1))
    # A disjoint endpoint summary, no predictive feature or receiver sees this file.
    np.savez_compressed(HERE/(group+".npz"), periods=months,n=np.stack(counts),yes=np.stack(frequencies),
                        asset=index,t=stamp.astype("u4"),assets=assets,stats=compact,
                        exact=answers[edits],edits=edits.astype("u4"))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="*")
    args=p.parse_args()
    for group in args.groups or GROUPS:
        build(group)
