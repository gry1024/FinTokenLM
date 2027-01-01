"""Offline reconstruction of latency, long-window accuracy and communication costs."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None

import numpy as np
from proof.read import load, Calendar
from meaning.ties.score import apply
from meaning.read import DATA, STARTS, FAMILIES

REPS = json.loads((HERE/"machine.json").read_text())["repetitions"]
TABLES = {k: (HERE.parent if k == "W" else HERE.parent / "wire") / (k+".u16")
          for k in ("W", "C", "S", "mean")}


def write(name, rows):
    with (HERE/name).open("w", newline="", encoding="utf-8") as f:
        keys = list(rows[0])
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def measurements(episodes):
    with (HERE/"batches.csv").open() as f:
        data = list(csv.DictReader(f))
    np.testing.assert_array_equal([int(r["t"]) for r in data], episodes)
    raw = {k: np.array([float(r[k]) for r in data])/1000
           for k in data[0] if k.endswith("_ns")}
    def summarize(name, source, repeat, x):
        return dict(stage=name, clock=source, reps=repeat, n=len(x), mean_us=float(x.mean()),
                    p50_us=float(np.median(x)), p95_us=float(np.quantile(x, .95)),
                    p99_us=float(np.quantile(x, .99)))
    stats = []
    comparisons = []
    for source in ("cpu", "wall"):
        v = {k: raw[k+"_"+source+"_ns"] for k in REPS}
        stats.extend([summarize(k, source, REPS[k], v[k]) for k in REPS])
        for entry in ("cells", "X"):
            full = v[entry+"_W"]
            for k in ("C", "S", "teacher"):
                key = entry+"_"+k+("_tape" if entry=="X" and k=="C" else "")
                extra = full-v[key]
                if k == "teacher":
                    extra += v["recv_W22"]-v["recv_prob22"]
                comparisons.append(dict(
                    input=entry, reference=k, clock=source, mean_us=float(extra.mean()),
                    median_us=float(np.median(extra)), daily_ms_288=float(extra.mean()*.288),
                    n_positive=int((extra>0).sum()), n=len(extra),
                ))
    write("timing.csv", stats)
    write("extra.csv", comparisons)
    return dict(
        stages={r["stage"]: r for r in stats if r["clock"]=="cpu"},
        one_recipient=[r for r in comparisons if r["clock"]=="cpu"],
        batches=len(data), only_x_mismatch=sum(int(r["X_C_only_disagreements"]) for r in data),
    )


def quality():
    meta, z = load("blind")
    cal = Calendar(meta, z, 168)
    with np.load(DATA/"december.npz") as f, np.load(HERE.parent/"challenge/december.npz") as c:
        ids = dict(W=f["codes"][:, 3], S=f["codes"][:,4], C=c["C"],
                   mean=np.zeros(len(z["asset"]), "u1"))
        assert np.array_equal(f["asset"],z["asset"]) and np.array_equal(f["t"], z["t"])
        y = apply("blind", f["t"], f["asset"], np.unpackbits(f["labels"], axis=1, count=66),
                  "also_double")[:, 44:]
    prob = {k: np.fromfile(file, "<u2").reshape(-1, 66)[ids[k], 44:] for k, file in TABLES.items()}
    with np.load(HERE/"teacher.npz") as f:
        assert f["assets"].tolist() == meta["assets"]
        times = f["t"]
        assert np.array_equal(np.repeat(times,16), z["t"])
        assert np.all(np.arange(16) == z["asset"].reshape(-1,16))
        prob["teacher"] = f["probabilities"].reshape(-1, 22)
    scores = {}
    for k, reading in prob.items():
        e = (reading.astype("d")/10000-y) ** 2
        scores[k] = np.column_stack([e[:, i:j].mean(1) for i,j in zip(STARTS[:-1], STARTS[1:])])
    rows = []
    for task, cols in (("long", slice(5)), ("no_jump", slice(4)),
                       *((name, slice(j,j+1)) for j, name in enumerate(FAMILIES))):
        for k in ("C", "S", "teacher", "mean"):
            a = scores["W"][:, cols].mean(1)
            b = scores[k][:, cols].mean(1)
            r = cal.paired(a, b)
            lo, hi = r["blocks"]["168"]["percent"]
            rows.append(dict(task=task, ref=k, n=r["n"], W=r["model"], other=r["reference"],
                             absolute=r["absolute"], pct=r["percent"], low=lo, high=hi,
                             better_markets=r["wins"], markets=r["assets"]))
    write("accuracy.csv", rows)
    # Supplement only. Reducing quantization precision changes the information
    # available to the recipient. Always show all five agreed rates.
    cuts = []
    one = []
    with np.load(DATA / "fit-december.npz") as f:
        tasks = f["labels"][44:]
    W = prob["W"].astype("d")/10000
    for bits in (2, 3, 4, 5, 8):
        levels = (1 << bits)-1
        direct = np.rint(prob["teacher"].astype("d") * levels/10000)/levels
        e = (direct-y)**2
        manual = np.column_stack([e[:,i:j].mean(1) for i,j in zip(STARTS[:-1],STARTS[1:])])
        r = cal.paired(scores["W"].mean(1), manual.mean(1))
        lo, hi = r["blocks"]["168"]["percent"]
        task_loss = np.mean((W-y)**2, axis=0)
        cuts.append(dict(bits_per_probability=bits, all22_bytes=16*22*bits//8,
                         one_task_bytes=16*bits//8, W=r["model"], direct=r["reference"],
                         pct=r["percent"], low=lo, high=hi,
                         W_better_tasks=int((task_loss < e.mean(0)).sum())))
        if bits == 5:
            for j, event in enumerate(tasks):
                a = cal.paired((W[:, j]-y[:, j])**2, e[:, j])
                l, h = a["blocks"]["168"]["percent"]
                one.append(dict(event=event, W=a["model"], direct=a["reference"],
                                pct=a["percent"], low=l, high=h, assets_better=a["wins"]))
    write("reduced.csv", cuts)
    write("one_task.csv", one)
    return times, [r for r in rows if r["task"]=="long"]


def wire():
    with np.load(ROOT/"src/language/weights/lexicon.npz") as f:
        net = [m for m in f if m.endswith(("_weight","_bias"))]
        def array_cost(keys):
            return sum(f[m].nbytes for m in keys)
        normalize = ["xmean", "xsd"]
        size = dict(
            teacher_elements=sum(f[k].size for k in net),
            teacher_arrays=array_cost(normalize+net),
            W_arrays=array_cost(normalize+net+["center","factor","book"]),
            S_arrays=array_cost(normalize+["shape"]),
            lexicon_file=(ROOT/"src/language/weights/lexicon.npz").stat().st_size,
            code_tables={k: file.stat().st_size for k,file in TABLES.items()},
            pocket_snapshot=(ROOT/"pocket.html").stat().st_size if (ROOT/"pocket.html").is_file() else None,
            units16=16*3*8,
        )
    amount = dict(
        word=16*5//8, direct22=16*22*2, direct14bits=16*22*14//8, direct66=16*66*2,
        direct_one=16*2, simple_notice_mask=16//8, x64=16*64*4,
        kline5=16*(6*8+4), cells15_new=16*20*8*8, cells15_hour=16*240*8*8,
        cells15_with_warmup=16*260*8*8
    )
    def first_win(fixed, direct):
        return fixed // (direct-amount["word"]) + 1
    horizon = (
        ("full_22", 4224, "direct22"), ("full_22_14bits", 4224,"direct14bits"),
        ("small_22",32*22*2,"direct22"), ("full_66",4224,"direct66"),
        ("full_one",4224,"direct_one"), ("small_one",32*2,"direct_one"),
    )
    limits = []
    for name, fixed, raw in horizon:
        baseline = amount[raw]
        threshold = first_win(fixed,baseline)
        limits.append(dict(case=name, initial=fixed, batch=amount["word"], other_batch=baseline,
                           first_strict_win=threshold, saving_288=288*(baseline-amount["word"])-fixed))
    write("payload.csv", limits)
    return dict(fixed=size, payload=amount, crossover=limits)


def main():
    times, rows = quality()
    time_summary = measurements(times)
    result = dict(wire=wire(), latency=time_summary, accuracy=rows)
    (HERE/"summary.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    for row in rows:
        print(row["ref"], np.round([row[k] for k in ("W","other","pct","low","high")], 6))
    for row in time_summary["one_recipient"]:
        print(row["input"], row["reference"], "mean us", round(row["mean_us"],2),
              "per 288 batches, ms", round(row["daily_ms_288"],2))


if __name__ == "__main__":
    main()
