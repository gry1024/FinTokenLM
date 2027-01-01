"""Refit all fixed one-hot readers from the stored sufficient statistics, CPU only."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
from meaning.read import DATA, FAMILIES, GROUPS, READERS, OFFSETS, reader, losses
from proof.read import load, Calendar, test, holm

NAMES = ("base", "word", "shape", "ratio", "count", "C", "H")
PAIRS = tuple(("word", k) for k in NAMES if k != "word") + (
    ("C", "base"), ("H", "base"), ("C", "shape"), ("H", "shape")
)
PRIMARY = tuple((r, sample, metric) for r in ("C", "H")
                for sample, metric in (("all", "all"), ("dense", "no_jump")))
FIELDS = {"all": (0, 5), "no_jump": (0, 4), "body_flow": (2, 4)}
FIELDS.update({v: (i, i + 1) for i, v in enumerate(FAMILIES)})


def replace(book, stored, month, name):
    """Replace W by a new 32-bin categorical index, preserving the original solver."""
    j = {"C": 0, "H": 1}[name]
    k = int(np.flatnonzero(stored["months"] == month)[0])
    pair = stored["pairs"][k, j]
    pos = stored["targets"][k, j]
    end = int(OFFSETS[3])
    gram = np.block([[book["gram"][:end, :end], pair.T], [pair, np.diag(pair[:, 0])]])
    cross = np.vstack([book["cross"][:end], pos])
    return dict(gram=gram, cross=cross)


def counter(book, stored, ids, code, month, name):
    fixed = np.column_stack([ids[:, :3], code])
    return reader(replace(book, stored, month, name), fixed, READERS["word"])


def rows(group):
    meta, z = load(group)
    with np.load(DATA / (group + ".npz")) as f:
        ids = f["codes"]
        assert np.array_equal(f["t"], z["t"]) and np.array_equal(f["asset"], z["asset"])
        answer = np.unpackbits(f["labels"], count=66, axis=1)
    with np.load(HERE / (group + ".npz")) as f:
        codes = dict(f)
    return meta, z, ids, answer, codes


def forecast(meta, z, ids, answer, codes):
    months = z["t"].astype("datetime64[s]").astype("datetime64[M]")
    stored = dict(np.load(HERE / "readers.npz"))
    results = {k: np.empty((meta["n"], 5)) for k in NAMES}
    for m in meta["months"]:
        with np.load(DATA / (m + ".npz")) as f:
            book = dict(f)
        take = months == np.datetime64(m)
        target = answer[take]
        pack = ids[take]
        for k in results:
            if k in ("C", "H"):
                p = counter(book, stored, pack, codes[k][take], m, k)
            else:
                p = reader(book, pack, READERS[k])
            results[k][take] = losses(p, target).astype("f").mean(1, dtype=float)
    return results


def masks(codes):
    a, c = codes["active"], codes["C"] // 4
    # 15s close changes >=60 is exactly the upper three C bins.
    return dict(
        all=np.ones(len(a), bool), sparse=a < 60, middle=(a >= 60) & (a < 120),
        active=a >= 120, still=(a >= 120) & (c < 5), dense=(a >= 120) & (c >= 5),
    )


def evaluate(group):
    meta, z, ids, answer, codes = rows(group)
    score = forecast(meta, z, ids, answer, codes)
    cal = Calendar(meta, z, 168)
    comparisons = []
    levels = []
    answer_id = z["asset"]
    for s, selected in masks(codes).items():
        count = int(selected.sum())
        exposure = np.bincount(answer_id[selected], minlength=len(meta["assets"]))
        nn = cal.resample(np.bincount(cal.row, selected, minlength=meta["hours"]))
        tasks = FIELDS if s in ("all", "dense") else {k: FIELDS[k] for k in ("all", "no_jump")}
        for f, (low, stop) in tasks.items():
            loss = {k: v[:, low:stop].mean(1) for k,v in score.items()}
            base_stats = dict(
                group=group, sample=s, task=f, n=count, markets=int((exposure>0).sum()),
                markets_100=int((exposure>=100).sum())
            )
            means = {}
            draws = {}
            sums = {}
            for key,v in loss.items():
                hourly = np.bincount(cal.row, selected * v, minlength=meta["hours"])
                means[key] = hourly.sum()/count
                draws[key] = cal.resample(hourly)
                sums[key] = np.bincount(answer_id, selected * v, minlength=len(exposure))
            levels.append(dict(**base_stats, **means))
            for a,b in PAIRS:
                gain = means[b]-means[a]
                denominator = draws[b]
                good = (nn>0) & (denominator>1.e-14)
                delta = denominator[good]-draws[a][good]
                ci,p = test(delta / nn[good], gain)
                bounds = np.quantile(100*delta/denominator[good], [.025, .975])
                wins = sums[b] > sums[a]
                comparisons.append(dict(
                    **base_stats, pair=a+"/"+b, absolute=gain, lower=ci[0], upper=ci[1],
                    pct=100*gain/means[b], low=bounds[0], high=bounds[1], p=p,
                    wins=int(wins.sum()), wins_100=int((wins & (exposure>=100)).sum()),
                    contribution=gain*count/meta["n"],
                ))
    return levels, comparisons


def adjudicate(rows):
    tests = {}
    for b,s,f in PRIMARY:
        rec = {r["group"]: r for r in rows if r["pair"]=="word/"+b and r["sample"]==s
               and r["task"]==f}
        assert set(rec)==set(GROUPS)
        tests[b+"/"+s+"/"+f] = dict(
            pct={g: v["pct"] for g,v in rec.items()},
            worst_p=max(v["p"] for v in rec.values()),
            all_positive=bool(min(v["low"] for v in rec.values())>0),
        )
    for v,corrected in zip(tests.values(), holm([r["worst_p"] for r in tests.values()])):
        v.update(holm=corrected, supported=bool(corrected<.05 and v["all_positive"]))
    return tests


def contributions(records):
    """Decompose W minus C score gains by family and by disjoint history strata."""
    out = []
    for g in GROUPS:
        values = {(r["sample"], r["task"]): r for r in records
                  if r["group"] == g and r["pair"] == "word/C"}
        main = values["all", "all"]
        for axis, keys in (
            ("family", [("all", f) for f in FAMILIES]),
            ("activity", [(s, "all") for s in ("sparse", "middle", "still", "dense")]),
        ):
            total = 0.0
            for key in keys:
                row = values[key]
                # Five families count equally. Stratum means already include n/total.
                delta = row["contribution"] / (len(FAMILIES) if axis == "family" else 1)
                total += delta
                out.append(dict(
                    group=g, axis=axis, category=key[1] if axis == "family" else key[0],
                    n=row["n"], absolute=delta, net=main["absolute"],
                    share_percent=100*delta/main["absolute"],
                ))
            assert np.isclose(total, main["absolute"], rtol=1e-9, atol=1.e-12)
    return out


def write_csv(path, rows):
    with (HERE / path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    levels, comparisons = [], []
    for group in GROUPS:
        a,b = evaluate(group)
        levels.extend(a)
        comparisons.extend(b)
    write_csv("means.csv", levels)
    write_csv("comparisons.csv", comparisons)
    write_csv("contribution.csv", contributions(comparisons))
    tests = adjudicate(comparisons)
    text = json.dumps(tests, indent=1, allow_nan=False)
    (HERE / "joint.json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
