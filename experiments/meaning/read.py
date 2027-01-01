"""A transfer probe with a single packet and 66 future-event indicators."""

from __future__ import annotations
from pathlib import Path
import sys
import json
import csv
import argparse
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from proof.read import load, Calendar, holm

GROUPS = ("cohort", "early", "transfer", "prior")
CARDS = np.array([48, 16, 14, 32, 32, 32, 32], "i4")
OFFSETS = 1 + np.r_[0, np.cumsum(CARDS[:-1])].astype("i4")
DIM = int(1 + CARDS.sum())

FAMILIES = ("amplitude", "count", "body", "flow", "jump")
STEPS = (5, 15, 60)
STARTS = [0, 8, 13, 16, 19, 22]
TESTS = ("word/base", "word/shape", "word/ratio", "word/count", "both/ratio", "both/special")
READERS = {
    "mean": (),
    "alone": (3,),
    "base": (0, 1, 2),
    "word": (0, 1, 2, 3),
    "shape": (0, 1, 2, 4),
    "ratio": (0, 1, 2, 5),
    "count": (0, 1, 2, 6),
    "both": (0, 1, 2, 5, 3),
    "special": (0, 1, 2, 5, 6),
}
OTHERS = ("alone/mean", "profile/mean", "profile/alone", "word/alone", "both/word")
DATA = HERE / "data"
REG = 128.0


def reader(d, ids, fields, reg=REG):
    index = (
        np.r_[0, np.concatenate([OFFSETS[j] + np.arange(CARDS[j]) for j in fields])]
        if fields
        else np.array([0])
    )
    left = d["gram"][np.ix_(index, index)].astype("d")
    left += np.diag(np.r_[0, np.repeat(float(reg), len(index) - 1)])
    beta = np.linalg.solve(left, d["cross"][index])
    pred = np.broadcast_to(beta[0], (len(ids), 66)).copy()
    start = 1
    for j in fields:
        pred += beta[start + ids[:, j].astype("i4")]
        start += CARDS[j]
    return pred.clip(0, 1)


def losses(pred, answer):
    blocks = ((pred - answer) ** 2).reshape(-1, 3, 22)
    return np.stack([blocks[:, :, i:j].mean(2) for i, j in zip(STARTS[:-1], STARTS[1:])], axis=-1)


def result(group, reg=REG):
    meta, z = load(group)
    n = meta["n"]
    clock = Calendar(meta, z, 168)
    with np.load(DATA / (group + ".npz")) as f:
        ids = f["codes"]
        answer = np.unpackbits(f["labels"], axis=1, count=66)
        assert np.array_equal(f["t"], z["t"]) and np.array_equal(f["asset"], z["asset"])
    months = z["t"].astype("datetime64[s]").astype("datetime64[M]")
    names = (*READERS, "profile")
    store = {k: np.empty((n, 3, 5), dtype="f") for k in names}
    sums = {k: np.zeros(66) for k in names}
    no_censor = np.bincount(z["asset"], minlength=len(meta["assets"])) == meta["hours"]
    complete = no_censor[z["asset"]]
    train = {}
    for m in meta["months"]:
        take = months == np.datetime64(m)
        y = answer[take]
        c = ids[take]
        with np.load(DATA / (m + ".npz")) as f:
            d = dict(f)
        assert d["end"] <= z["t"][take].min()
        assert all(
            v.startswith(FAMILIES[j])
            for h in range(3)
            for j, (a, b) in enumerate(zip(STARTS, STARTS[1:]))
            for v in d["labels"][h * 22 + a : h * 22 + b]
        )
        train[m] = int(d["gram"][0, 0])
        for k in names:
            p = d["center"][c[:, 3]] if k == "profile" else reader(d, c, READERS[k], reg)
            store[k][take] = losses(p, y)
            sums[k] += ((p - y) ** 2).sum(0)
    risk = {k: v.astype("d").mean((1, 2)) for k, v in store.items()}
    fields = {"all": (slice(None), slice(None)), "excluding_vol": (slice(None), slice(1, None))}
    fields.update({v: (slice(None), slice(j, j + 1)) for j, v in enumerate(FAMILIES)})
    fields.update({str(v): (slice(j, j + 1), slice(None)) for j, v in enumerate(STEPS)})
    summary = dict(
        n=n,
        complete=int(complete.sum()),
        months=meta["months"],
        assets=meta["assets"],
        train=train,
        fields=d["labels"].tolist(),
        events=answer.sum(0).tolist(),
        pairs={},
    )
    summary["means"] = {
        k: dict(
            average=risk[k].mean(),
            by_family=x.mean(0, dtype=float).tolist(),
            by_event=(sums[k] / n).tolist(),
        )
        for k, x in store.items()
    }
    for key in (*TESTS, *OTHERS):
        k, b = key.split("/")
        pairs = {}
        for tag, (row, col) in fields.items():
            if tag != "all" and key not in TESTS:
                continue
            x, y = [store[item][:, row, col].mean((1, 2), dtype="d") for item in (k, b)]
            v = clock.paired(x, y)
            post = v["blocks"]["168"]
            comp = x[complete].mean() / y[complete].mean()
            pairs[tag] = dict(
                estimate=v["percent"],
                ci=post["percent"],
                p=post["p"],
                complete=float(100 * (1 - comp)),
                absolute=v["absolute"],
                months=v["monthly"],
                wins=v["wins"],
                assets=v["assets"],
            )
        summary["pairs"][key] = pairs
    print(group, n, "hours", int(complete.sum()), "on complete symbols")
    for k in (*TESTS, *OTHERS):
        f = summary["pairs"][k]["all"]
        print(
            " ",
            k,
            round(f["estimate"], 4),
            np.round(f["ci"], 4),
            f["wins"],
            f["assets"],
            round(f["complete"], 4),
        )
        if k in TESTS:
            print(
                "     families", np.round([summary["pairs"][k][tag]["estimate"] for tag in FAMILIES], 3)
            )
    return summary


def jointly(panels):
    p = [max(d["pairs"][k]["all"]["p"] for d in panels.values()) for k in TESTS]
    result = {}
    for k, v, q in zip(TESTS, p, holm(p)):
        ok = all(d["pairs"][k]["all"]["ci"][0] > 0 for d in panels.values()) and q < 0.05
        result[k] = dict(max_p=v, holm=q, supported=bool(ok))
    return result


def save(panels, joint):
    with (HERE / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(dict(panels=panels, joint=joint), f, indent=1, allow_nan=False)
        f.write("\n")
    with (HERE / "evidence.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "group",
                "pair",
                "task",
                "market_hours",
                "gain_pct",
                "low",
                "high",
                "p",
                "holm_all",
                "wins",
                "assets",
                "complete_only_pct",
            ]
        )
        for g, d in panels.items():
            for k, pairs in d["pairs"].items():
                for task, v in pairs.items():
                    q = joint.get(k, {}).get("holm", "") if task == "all" else ""
                    w.writerow(
                        [
                            g,
                            k,
                            task,
                            d["n"],
                            v["estimate"],
                            *v["ci"],
                            v["p"],
                            q,
                            v["wins"],
                            v["assets"],
                            v["complete"],
                        ]
                    )
    with (HERE / "events.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["group", "event", "n", "positives", *READERS, "profile"])
        for g, d in panels.items():
            for j, field in enumerate(d["fields"]):
                w.writerow(
                    [
                        g,
                        field,
                        d["n"],
                        d["events"][j],
                        *[d["means"][k]["by_event"][j] for k in (*READERS, "profile")],
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="*")
    p.add_argument("--save", action="store_true")
    p.add_argument("--ridge", type=float, default=REG)
    a = p.parse_args()
    if a.save and (a.ridge != REG or (a.groups and set(a.groups) != set(GROUPS))):
        p.error("save uses the full design")
    vals = {g: result(g, a.ridge) for g in a.groups or GROUPS}
    if set(vals) == set(GROUPS):
        joint = jointly(vals)
        print("Four groups", joint)
        if a.save:
            save(vals, joint)
