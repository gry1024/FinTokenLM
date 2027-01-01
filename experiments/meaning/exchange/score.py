"""Offline paired comparisons of unchanged five-bit tables. Python + NumPy."""
from __future__ import annotations

from pathlib import Path
import csv
import json
import os
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from meaning.read import FAMILIES, STEPS, losses
from proof.read import Calendar, holm

SCHEMES = ("source", "local", "binance")
CONTROLS = ("C", "H", "S", "mean")
WINDOWS = ((1, 0), (3, 0), (12, 1))


def tables():
    reader = {}
    for k in ("W", *CONTROLS):
        path = HERE.parent / ("" if k == "W" else "wire") / (k+".u16")
        n = 1 if k == "mean" else 32
        reader[k] = np.fromfile(path, "<u2").reshape(n, 66).astype("d") / 10000
    return reader


def data():
    with np.load(HERE / "panel.npz") as f:
        return dict(f)


def calendar(d, hours=168):
    meta = dict(assets=d["assets"].tolist(), hours=len(np.unique(d["t"])))
    z = dict(t=d["t"], asset=d["asset"], previous=np.zeros(len(d["t"])))
    return Calendar(meta, z, hours)


def packet(d, scheme):
    ids = dict(zip(d["arms"], d[scheme + "_codes"].T))
    ids["mean"] = np.zeros(len(d["t"]), "u1")
    y = np.unpackbits(d[scheme + "_labels"], axis=1, count=66)
    return ids, y


def exact(d, scheme, y):
    key = "binance" if scheme == "binance" else "source"
    values = d[key + "_endpoints"]
    twice = (d[scheme + "_units"][d["asset"], 2]*2).astype("i8")
    result = []
    for j, (k, gap) in enumerate(WINDOWS):
        c0, c1, n, past = values[:, j, :].T
        n, past = n.astype("i8"), past.astype("i8")
        # ((60 F + 6 k U)/(5 k B + 6 k U)) > percent/100, U = twice the unit.
        a = 100 * (60*n + 6*k*twice)
        b = (5*k*past + 6*k*twice)[:, None] * np.array([35, 66, 100, 175, 300])
        np.testing.assert_array_equal(a[:, None] > b, y[:, 22*j+8:22*j+13])
        np.testing.assert_array_equal(c1 > c0, y[:, 22*j+14])
        scale, v, flow, jump = d[scheme + "_continuous"][:, j].T
        price_unit = d[scheme + "_units"][d["asset"], 0]
        body = np.log(c1/c0)*1.e4/price_unit/(v+.1)
        amp = (v/np.sqrt(k)+.1)/(scale+.1)
        complete = np.column_stack([
            amp[:, None] > [.45, .65, .85, 1., 1.3, 1.6, 2.2, 3.], a[:, None] > b,
            body > -.7, c1 > c0, body > .7, flow[:, None] > [-.3, 0., .3],
            jump[:, None] > [.3, .5, .75],
        ])
        np.testing.assert_array_equal(complete, y[:, 22*j:22*(j+1)])
        result.append(dict(minutes=k*5, gap=gap*5, flat=int((c1 == c0).sum()),
                           empty=int((n == 0).sum()), count_ties=int((a[:, None] == b).sum())))
    return result


def evaluate(d, table, scheme, clock, day):
    ids, y = packet(d, scheme)
    by_asset = []
    values, extra = {}, {}
    for k, idx in ids.items():
        prob = table[k][idx]
        values[k] = losses(prob, y)
        extra[k] = ((prob - y) ** 2).mean(1)
    full = {k: a.mean((1, 2)) for k, a in values.items()}
    sparse = d[scheme + "_active"] < 60
    tasks = [
        ("all", full, None),
        ("no_jump", {k: a[:, :, :4].mean((1, 2)) for k, a in values.items()}, None),
        ("equal66", extra, None),
        ("sparse", full, sparse),
        ("active", full, ~sparse),
    ]
    for j, name in enumerate(FAMILIES):
        tasks.append((name, {k: a[:, :, j].mean(1) for k, a in values.items()}, None))
    for j, h in enumerate(STEPS):
        tasks.append((str(h)+"min", {k: a[:, j].mean(1) for k, a in values.items()}, None))
    # The following rows were added after observing the time-window reversal.
    duration_rows = []
    for j, h in enumerate(STEPS):
        for f, name in enumerate((*FAMILIES, "no_jump", "all")):
            def selected(a):
                if name == "all":
                    return a[:, j].mean(1)
                if name == "no_jump":
                    return a[:, j, :4].mean(1)
                return a[:, j, f]
            w, c = [selected(values[k]) for k in ("W", "C")]
            stat = clock.paired(w, c)
            week = stat["blocks"]["168"]
            duration_rows.append(dict(
                scheme=scheme, minutes=h, family=name, W=w.mean(), C=c.mean(), absolute=stat["absolute"],
                low_abs=week["absolute"][0], high_abs=week["absolute"][1], pct=stat["percent"],
                low=week["percent"][0], high=week["percent"][1], wins=stat["wins"],
            ))
    reversal = {}
    for name, m in (("all", 5), ("no_jump", 4)):
        delta = (values["C"] - values["W"])[:, :, :m].mean(2)
        shift = delta[:, 2] - delta[:, 0]
        draw = clock.resample(np.bincount(clock.row, shift)) / len(shift)
        reversal[name] = dict(extra=float(shift.mean()), interval=np.quantile(draw, [.025, .975]).tolist())
    rows = []
    for task, scores, subset in tasks:
        for k in CONTROLS:
            a, b = scores["W"], scores[k]
            est = clock.paired(a, b, subset)
            week = est["blocks"]["168"]
            principal = task == "all"
            daily = day.paired(a, b, subset)["blocks"]["24"]["percent"] if principal else ("", "")
            rows.append(dict(
                scheme=scheme, task=task, ref=k, n=est["n"], W=est["model"], comparator=est["reference"],
                absolute=est["absolute"], absolute_low=week["absolute"][0], absolute_high=week["absolute"][1],
                pct=est["percent"], low=week["percent"][0], high=week["percent"][1], p=week["p"],
                holm="", wins=est["wins"], assets=est["assets"], drop_min=est["loo"][0],
                drop_max=est["loo"][1], day_low=daily[0], day_high=daily[1],
            ))
    for j, symbol in enumerate(d["assets"]):
        on = d["asset"] == j
        scores = {k: x[on].mean() for k, x in full.items()}
        by_asset.append(dict(
            scheme=scheme, symbol=symbol, n=int(on.sum()), sparse=int(sparse[on].sum()),
            distinct_W=len(np.unique(ids["W"][on])), **scores, gain_C=100*(1-scores["W"]/scores["C"]),
            **{f"gain_C_{h}min": 100*(1-values["W"][on, w].mean()/values["C"][on, w].mean())
               for w, h in enumerate(STEPS)},
            gain_S=100*(1-scores["W"]/scores["S"]),
        ))
    summary = dict(
        n=len(y), events=exact(d, scheme, y), positive=y.sum(0).tolist(),
        units=d[scheme + "_units"].tolist(),
        counts={k: np.bincount(v, minlength=len(table[k])).tolist() for k, v in ids.items()},
        metrics={k: dict(average=a.mean(), grid=a.mean(0).tolist()) for k, a in values.items()},
    )
    summary["reversal"] = reversal
    return rows, by_asset, summary, duration_rows


def decompose(d, table, clock):
    """Two-order average of input-unit and label-unit effects on C loss minus W loss."""
    ids0, y0 = packet(d, "source")
    ids1, y1 = packet(d, "local")
    def advantage(codes, y):
        def score(key):
            return losses(table[key][codes[key]], y).mean((1, 2))
        return score("C") - score("W")
    a, b = advantage(ids0, y0), advantage(ids1, y0)
    c, e = advantage(ids0, y1), advantage(ids1, y1)
    inp = .5 * (b - a + e - c)
    label = .5 * (c - a + e - b)
    def ci(v):
        draw = clock.resample(np.bincount(clock.row, v)) / len(v)
        return dict(delta=float(v.mean()), interval=np.quantile(draw, [.025, .975]).tolist())
    flip = y1 != y0
    return dict(n=len(a), total_bits=int(y0.size), changed_bits=int(flip.sum()),
                changed_rows=int(flip.any(1).sum()), changed_per_question=flip.sum(0).tolist(),
                changed_ids={k: int((ids0[k] != ids1[k]).sum()) for k in ("W","C","H","S")},
                source=float(a.mean()), local=float(e.mean()),
                total=ci(e-a), inputs=ci(inp), labels=ci(label))


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    d = data()
    table = tables()
    clock, day = calendar(d), calendar(d, 24)
    results, assets, panels, times = [], [], {}, []
    for s in SCHEMES:
        rows, per_asset, panels[s], windows = evaluate(d, table, s, clock, day)
        times.extend(windows)
        results.extend(rows)
        assets.extend(per_asset)
    family = [v for v in results if v["task"] == "all" and v["scheme"] != "binance"]
    for r, adjusted in zip(family, holm([r["p"] for r in family])):
        r["holm"] = adjusted
    for r in results:
        if r["task"] == "all":
            panels[r["scheme"]].setdefault("pairs", {})["W/"+r["ref"]] = r
            print(r["scheme"], "W/"+r["ref"], round(r["W"], 7), round(r["comparator"], 7),
                  np.round([r["pct"], r["low"], r["high"]], 4), r["wins"], r["holm"])
    diff = decompose(d, table, clock)
    print("changed", diff["changed_ids"], diff["changed_bits"])
    print("gain difference", diff["total"], diff["inputs"], diff["labels"])
    write("comparisons.csv", results)
    write("assets.csv", assets)
    write("windows.csv", times)
    summary = dict(assets=d["assets"].tolist(), tasks=d["keys"].tolist(),
                   horizons=STEPS, families=FAMILIES, panels=panels, decompose=diff)
    (HERE / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=1)+"\n")


if __name__ == "__main__":
    run()
