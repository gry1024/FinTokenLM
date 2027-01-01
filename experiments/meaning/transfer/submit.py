"""Fix April units for all dates. Encode with the same July weights and no feedback."""

from __future__ import annotations
import sys
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
from engine.market import save, iso
from cohort import panel
from meaning.revision.learn import design, targets
from meaning.revision.read import tables
from meaning.transfer import obtain, freeze


def cells(a, m):
    with np.load(obtain.HOME / "cells" / f"{a}-{m}.npz") as o:
        return o["g"][19::20, 4]


def collect(a, i, m, units, sender):
    month = np.datetime64(m, "M")
    prev = str(month - 1)
    past, t0 = panel.monthfile("keep-july", a, prev)
    now, t1 = panel.monthfile("keep-july", a, m)
    b = np.vstack([past[-372:], now])
    t = np.r_[t0[-372:], t1].astype("i8")
    assert (np.diff(t) == 300).all() and t[371] == panel.date(m)
    h = np.arange(t[371], min(t[-1], panel.date(m, 1)) - 3899, 3600, dtype="i8")
    if not len(h):
        return
    j = np.searchsorted(t, h)
    # design uses trailing windows ending at each j. No t+1 value is an input.
    x, c = design(b, t, units, j)
    ids, p = freeze.encode(x, c, *sender)
    close = np.r_[cells(a, prev)[-372:], cells(a, m)]
    assert len(close) == len(b)
    truth = targets(b, units, j, close)
    prv = j[:, None] + np.arange(-11, 1)
    fwd = j[:, None] + np.arange(2, 14)
    rv = np.column_stack([np.linalg.norm(b[z, 11], axis=1) for z in (prv, fwd)])
    return dict(
        t=h.astype("<u4"),
        asset=np.full(len(h), i, "u1"),
        codes=ids,
        labels=np.packbits(truth, axis=1),
        teacher=p.astype("<f4"),
        vol=rv.astype("<f4"),
        num=np.column_stack([b[z, 4].sum(1) for z in (prv, fwd)]).astype("<u4"),
    )


def export_case(a, m, t, sender, unit):
    prev = str(np.datetime64(m, "M") - 1)
    d0, h0 = panel.monthfile("keep-july", a, prev)
    d1, h1 = panel.monthfile("keep-july", a, m)
    b, when = np.vstack([d0, d1]), np.r_[h0, h1]
    j = np.searchsorted(when, t)
    b = b[j - 11 : j + 14]
    when = when[j - 11 : j + 14]
    j = np.array([11])
    x, c = design(b[:12], when[:12], unit, j)
    code, p = freeze.encode(x, c, *sender)
    tip = np.r_[cells(a, prev), cells(a, m)]
    close = tip[np.searchsorted(np.r_[h0, h1], when)]
    return dict(
        asset=a,
        t=int(t),
        utc=iso(t),
        units=unit.tolist(),
        utc5=when.tolist(),
        blocks=b.tolist(),
        last=close.tolist(),
        codes=dict(zip(freeze.ALL, code[0].tolist())),
        truth=targets(b, unit, j, close)[0].tolist(),
    )


def main():
    names = obtain.load()["assets"]
    source = obtain.load(obtain.OBSERVED)
    books = freeze.load()
    rows = []
    scale = {}
    for i, a in enumerate(names):
        trade, stamp = panel.monthfile("keep-july", a, obtain.EPOCH)
        assert stamp[-1] == panel.date("2026-05")
        u = panel.scale(trade)
        scale[a] = u
        for r in source[a][4:]:
            if r.get("rows", 0) == 0:
                continue
            measures = collect(a, i, r["month"], u, books)
            if measures is not None:
                rows.append(measures)
        print(a, source[a][-1]["month"], source[a][-1]["reason"], flush=True)
    z = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    order = np.lexsort((z["asset"], z["t"]))
    z = {k: v[order] for k, v in z.items()}
    # Include a small, raw-block example for off-line sender verification.
    tab = tables(freeze.ORIGIN)
    w, c = (tab[k][z["codes"][:, freeze.ALL.index(k)], 48] for k in ("W", "C"))
    where = np.flatnonzero((w >= 0.2) != (c >= 0.2))
    second = where[0] if len(where) else 0
    cases = []
    for pos in (0, second):
        t = int(z["t"][pos])
        a = names[z["asset"][pos]]
        q = export_case(a, iso(t)[:7], t, books, scale[a])
        assert list(q["codes"].values()) == z["codes"][pos].tolist()
        cases.append(q)
    (HERE / "examples.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1) + "\n")
    save(
        HERE / "hours.npz",
        **z,
        assets=np.array(names),
        arms=np.array(freeze.ALL),
        units=np.stack(list(scale.values())),
    )
    print(len(order), "market hours", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
