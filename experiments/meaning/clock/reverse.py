"""Pair the same five-minute question at :00 and :30. Archive is optional."""
from pathlib import Path
import sys
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from meaning.clock.read import DEV, CHECK, HERE, WEIGHT, panel, tables, write
from proof.read import Calendar, test, holm
import numpy as np


def short(raw, j, close):
    # Only the single block after the origin. All inputs have already closed at j.
    b, _, u = raw
    before = j[:, None] + np.arange(-11, 1)
    rv0 = np.sqrt(((b[before, 11] / u[0])**2).mean(1))
    ahead = b[j + 1]
    rv = ahead[:, 11] / u[0]
    ratio = (rv + .1) / (rv0 + .1)
    y = [ratio > a for a in (.45, .65, .85, 1., 1.3, 1.6, 2.2, 3.)]
    n0 = b[before, 4].sum(1).astype("i8")
    offset = int(u[2]*12)
    lhs = 100 * (60 * ahead[:, 4].astype("i8") + offset)
    y.extend(lhs > a * (5 * n0 + offset) for a in (35, 66, 100, 175, 300))
    d = ahead[:, 0] / u[0] / (rv + .1)
    y.extend([d > -.7, close[j+1] > close[j], d > .7])
    q = ahead[:, 5] / u[1]
    f = ahead[:, 6] * q / (q + .1)
    y.extend(f > a for a in (-.3, 0, .3))
    peak = (ahead[:, 12] / u[0]) / (rv + .1)
    y.extend(peak > a for a in (.3, .5, .75))
    return np.column_stack(y)


def build(group):
    from meaning.clock.build import ARMS, encoders, encode, save, panel as source, CACHE
    g = "revision-" + group if group in DEV else group
    z, _, truth = panel(group)
    dates = z["t"].astype("datetime64[s]").astype("datetime64[M]")
    names = ARMS if group != "prior" else ARMS[:4]
    ids = np.empty((len(truth), len(names)), "u1")
    y = np.empty((len(truth), 22), "u1")
    for m in np.unique(dates):
        lex, models = encoders(str(m))
        for i, asset in enumerate(z["assets"]):
            rows = np.flatnonzero((dates == m) & (z["asset"] == i))
            if not len(rows):
                continue
            raw, j, t = source.retrieve(g, asset, str(m))
            np.testing.assert_array_equal(t, z["t"][rows])
            with np.load(source.loc(g, asset, str(m-1))) as f:
                prev = f["end"].item()
            with np.load(CACHE / g / "cells" / f"{asset}-{m}.npz") as f:
                c = f["g"][19::20, 4]
            close = np.r_[np.full(371, np.nan), prev, c]
            np.testing.assert_array_equal(short(raw, j, close), truth[rows, :22])
            np.testing.assert_array_equal(raw[1][j+7], t + 35*60)
            y[rows] = short(raw, j+6, close)
            ids[rows] = encode(raw, j+6, lex, models)
        print(group, m, flush=True)
    save(HERE / "half" / (group + ".npz"), arms=np.array(names), codes=ids,
         y=np.packbits(y, axis=1))


def compare(group):
    z, ids, truth = panel(group)
    month = z["t"].astype("datetime64[s]").astype("datetime64[M]")
    clock = Calendar(dict(hours=len(np.unique(z["t"])), assets=z["assets"]), z, 168)
    with np.load(HERE / "half" / (group + ".npz")) as f:
        other = dict(zip(f["arms"].tolist(), f["codes"].T))
        outcomes = np.unpackbits(f["y"], axis=1, count=22)
    loss = {k:np.empty((2, 2, len(month))) for k in ids}
    for m in np.unique(month):
        rows = np.flatnonzero(month == m)
        for k, table in tables(m).items():
            for j, (code, y) in enumerate(((ids, truth), (other, outcomes))):
                answer = table[1:3, code[k][rows], :22]
                loss[k][j][:, rows] = ((answer - y[rows, :22])**2) @ WEIGHT
    n = clock.resample(clock.total(np.ones(len(month))).sum(1))
    result = []
    for k, values in loss.items():
        d0, d30 = values[:, 1] - values[:, 0]
        for label, delta in (("top", d0), ("half", d30), ("interaction", d0 - d30)):
            value = delta.mean()
            draws = clock.resample(clock.total(delta).sum(1)) / n
            bounds, p = test(draws, value)
            result.append(dict(group=group, arm=k, contrast=label, pairs=len(delta),
                difference=value, lo=bounds[0], hi=bounds[1], p=p,
                top_hour=values[0, 0].mean(), top_half=values[0, 1].mean(),
                half_hour=values[1, 0].mean(), half_half=values[1, 1].mean()))
    return result


def run(save):
    rows = []
    for g in DEV + CHECK:
        rows.extend(compare(g))
    keys = [(name, check) for name in ("W", "C") for check in ("half", "interaction")]
    batches = [[r for r in rows if r["group"] in CHECK and (r["arm"], r["contrast"]) == x] for x in keys]
    for batch, adj in zip(batches, holm([max(r["p"] for r in b) for b in batches])):
        for row in batch:
            row["holm"] = adj
        print(row["arm"], row["contrast"], *(round(r["difference"]*1e5,2) for r in batch), "p", round(adj,6))
    if save:
        write(HERE / "reverse.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    if args.build:
        for group in DEV + CHECK:
            build(group)
    run(args.save)
