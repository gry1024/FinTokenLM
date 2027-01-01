"""Recompute the 29-market two-review decision. Python + NumPy only."""

from __future__ import annotations
import csv
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[4]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from meaning.attention.summer.setting import (
    HERE,
    N,
    MINE,
    archive,
    CODES,
    TASKS,
    QUESTIONS,
    MONTHS,
    OLD,
)
from meaning.attention.summer import wire
from meaning.attention.decision.read import reader, make_clock
from meaning.attention.decision.wire import rank_weights
import numpy as np

MAIN = [
    pair
    for key in ("W", "V")
    for pair in [
        (key, "Prob"),
        (key, "L"),
        ("local_" + key, "static"),
        ("local_" + key, "local_Prob"),
        ("local_" + key, "L"),
    ]
]
SUPPORT = [
    ("local_W", key)
    for key in [
        "Pair",
        "Rank",
        "RVonly",
        "teacher",
        "local_Abs",
        "local_C",
        "local_U",
        "local_Q",
        "W",
        "L_W",
        "Rank_W",
        "RVonly_W",
    ]
]
SUPPORT += [
    ("teacher", "pooled"),
    ("pooled", "L"),
    ("teacher", "Rank"),
    ("teacher", "RVonly"),
    ("local_V", "local_W"),
]
OPTIONS = {"RV": slice(3), "nine": slice(9), "N": slice(3, 6), "J": slice(6, 9)}
POLICY = {"private": MINE, "all": N}


def load():
    d = archive()
    with np.load(HERE / "decisions.npz") as f:
        np.testing.assert_array_equal(d["names"], f["assets"])
        assert f["arms"].tolist() == CODES
        ids = np.column_stack([d["code"], f["ids"]])
        n, raw, local = f["n"], f["raw"], f["adj"]
        rank = f["rank"]
        bins = (f["gate"][:, None] >> (2 * np.arange(3))) & 3
    y = (d["rel"][:, :, None] & (np.arange(3) < bins[:, :, None])).reshape(-1, N, 9)
    data = {k: ids[:, i].reshape(-1, N) for i, k in enumerate(CODES)}
    tables = {}
    for i, k in enumerate(CODES):
        tables[k] = reader(n[i], raw[i])
        tables["local_" + k] = reader(n[i], local[i])
    static = np.rint(10000 * local[0].sum(1) / n[0].sum()).astype("u2")
    return d, y, data, tables, static, rank


def scores(d, ids, tables, static, rank):
    shape = (len(d["stamp"]), N, 9)
    yield "random", "full", np.zeros(shape, "u1")
    yield "static", "full", np.broadcast_to(static, shape)
    for key, words in ids.items():
        yield key, "full", tables[key][words]
        p = tables["local_" + key][np.arange(N), words]
        yield "local_" + key, "full", p
        if key == "W":
            avg = p.reshape(-1, N, 3, 3).sum(-1).astype("u2")
            yield "L_W", "L", avg.repeat(3, axis=-1)
            yield "Rank_W", "Rank", p
            yield "RVonly_W", "RVonly", p[:, :, :3]
    indiv = rank[:, :, :9]
    avg = rank[:, :, 9:].repeat(3, axis=-1)
    yield "teacher", "full", indiv
    yield "pooled", "full", avg
    yield "Pair", "Pair", indiv
    yield "L", "L", avg
    yield "Rank", "Rank", indiv
    yield "RVonly", "RVonly", indiv[:, :, :3]


def weights(n, mode):
    if mode == "full":
        lengths = [N] * 9
    elif mode == "L":
        lengths = [10] * 9
    else:
        lengths = wire.LISTS[mode]
    return np.array([rank_weights(N, n, k) for k in lengths])


def evaluate(y, p, mode):
    # Average each tied score over its occupied ranks, including list cutoffs.
    x = np.swapaxes(p, 1, 2).astype("i4")
    ix = np.argsort(-x, axis=2)
    s = np.take_along_axis(x, ix, axis=2)
    pos = np.arange(N, dtype="u1")
    left = np.maximum.accumulate(np.where(np.diff(s, prepend=-1, axis=2) != 0, pos, 0), axis=2)
    end = np.where(np.diff(s, append=-1, axis=2) != 0, pos + 1, N)
    right = np.minimum.accumulate(end[:, :, ::-1], axis=2)[:, :, ::-1]
    task = np.arange(x.shape[1])[:, None]
    a = np.take_along_axis(y.transpose(0, 2, 1)[:, : x.shape[1]], ix, axis=2)
    for group, count in POLICY.items():
        w = weights(count, mode)
        c = np.column_stack([np.zeros(len(w)), np.cumsum(w, axis=1)])
        award = (c[task, right] - c[task, left]) / (right - left)
        np.testing.assert_allclose(award.sum(2), 2, atol=1.0e-12)
        # Unit throughout is expected hits per 100 checks, two checks per hour.
        yield group, (award * a).sum(2) * 50


def summarize(d, y, ids, tables, static, rank):
    visits = {g: {} for g in POLICY}
    for key, mode, x in scores(d, ids, tables, static, rank):
        for group, hit in evaluate(y, x, mode):
            visits[group][key] = hit
    return visits


def rates(stamps, visits):
    monthly = stamps.astype("datetime64[s]").astype("datetime64[M]").astype(str)
    rows = []
    for group, arms in visits.items():
        for name, result in arms.items():
            k = result.shape[1]
            for task, columns in list(OPTIONS.items()) + list(zip(QUESTIONS, range(9))):
                if k == 3 and task not in ["RV", *QUESTIONS[:3]]:
                    continue
                y = result[:, columns]
                if y.ndim > 1:
                    y = y.mean(1)
                rows.append(
                    dict(
                        group=group,
                        method=name,
                        task=task,
                        rate=y.mean(),
                        hits=y.sum() / 50,
                        **{m: y[monthly == m].mean() for m in MONTHS},
                    )
                )
    return rows


def compare(stamps, private):
    boot = make_clock(stamps)
    rows = []
    for a, b in MAIN + SUPPORT:
        for task, col in OPTIONS.items():
            if task != "RV" and min(private[a].shape[1], private[b].shape[1]) == 3:
                continue
            primary = (a, b) in MAIN and task in ("RV", "nine")
            diff = (private[a][:, col] - private[b][:, col]).mean(1)
            draws = boot(diff) / 50
            lo, hi, lb, ub = np.quantile(draws, [0.025, 0.975, 0.00125, 0.99875])
            rows.append(
                dict(
                    method=a,
                    reference=b,
                    task=task,
                    primary=int(primary),
                    delta=diff.mean(),
                    lo=lo,
                    hi=hi,
                    wide_lo=lb if primary else "",
                    wide_hi=ub if primary else "",
                    passed=int(lb > 0) if primary else "",
                )
            )
    assert sum(r["primary"] for r in rows) == 20
    return rows


def payload():
    out = {}
    for key, counts in wire.LISTS.items():
        length = wire.bits(key)
        fallback = 100 * np.mean([sum(rank_weights(N, MINE, k)[k:]) / 2 for k in counts])
        assert length <= 5 * N
        out[key] = dict(bits=length, bytes=(length + 7) // 8, groups=counts, fill_pct=fallback)
    out["words"] = dict(
        bits=N * 5,
        bytes=(N * 5 + 7) // 8,
        shared_table=32 * 9 * 2,
        local_full=N * 32 * 9 * 2,
        local_sub=MINE * 32 * 9 * 2,
    )
    return out


def csvfile(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def main():
    batch = load()
    d, y = batch[:2]
    visits = summarize(*batch)
    stats = rates(d["stamp"], visits)
    paired = compare(d["stamp"], visits["private"])
    tab = dict(
        hours=len(d["stamp"]),
        market_hours=len(d["t"]),
        markets=d["names"].tolist(),
        checks=2 * len(d["stamp"]),
        payload=payload(),
        questions=QUESTIONS,
    )
    for group in POLICY:
        tab[group] = {
            k: {
                r["task"]: float(r["rate"])
                for r in stats
                if r["group"] == group and r["method"] == k
            }
            for k in visits[group]
        }
    tab["tests"] = {
        r["method"] + "/" + r["reference"] + ":" + r["task"]: {
            k: r[k] for k in ("delta", "lo", "hi", "wide_lo", "wide_hi", "passed")
        }
        for r in paired
        if r["primary"]
    }
    csvfile("rates.csv", stats)
    csvfile("tests.csv", paired)
    (HERE / "summary.json").write_text(
        json.dumps(tab, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    )
    for key in [
        "random",
        "static",
        "W",
        "V",
        "local_W",
        "local_V",
        "local_Prob",
        "Pair",
        "L",
        "Rank",
        "RVonly",
        "teacher",
    ]:
        z = tab["private"][key]
        print(key, round(z["RV"], 3), round(z["nine"], 3) if "nine" in z else "-")
    print("Primary", sum(row.get("passed") == 1 for row in paired), "of", len(tab["tests"]))


if __name__ == "__main__":
    main()
