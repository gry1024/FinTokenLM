"""Read bare-ID experiments from saved hourly forecasts. Requires NumPy only."""

from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from proof.read import Calendar, holm

DEST = HERE / "scores"
GROUPS = ("late", "first")
MAIN = ("W/T0", "W/S", "W/C", "W/D", "W/R", "V/W", "E/W", "XW/X", "XE/X", "M/X", "M/M0")
EXTRA = (
    "W/X",
    "V/X",
    "E/X",
    "E/T0",
    "D/T0",
    "C/T0",
    "S/T0",
    "R/T0",
    "W/full",
    "V/full",
    "full/plain",
    "full/continuous",
    "full/minute",
    "full/morph",
    "append/continuous",
    "original/continuous",
    "original/original0",
    "M/ME",
    "M/MV",
    "M/MC",
    "M/MS",
    "M/MD",
    "M/MR",
    "E/C",
    "E/R",
)
ORDERS = ("T0", "W", "S", "C", "D", "R", "V", "E", "X", "XW", "XE")
OLD = ("full", "plain", "continuous", "minute", "append", "morph")
TAGS = ORDERS + OLD


def pack(g):
    from engine.market import CACHE, save

    src = ROOT / "experiments/meaning/revision/results" / (g + ".npz")
    with np.load(src) as original:
        r = dict(original)
    month = np.unique(r["t"].astype("datetime64[s]").astype("datetime64[M]"))
    bags = {}
    stats = []
    for m in month:
        with np.load(CACHE / "alphabet" / str(m) / "scores.npz") as z:
            for k in z.files:
                if k.startswith("crps__") or k.startswith("tail__"):
                    stats.append((g, str(m), *k.split("__"), len(z["t"]), z[k].mean(dtype="d")))
                else:
                    bags.setdefault(k, []).append(z[k])
    data = {k: np.concatenate(v) for k, v in bags.items()}
    for k in ("t", "asset"):
        assert np.array_equal(r[k], data[k])
    for k in ("C", "V", "D"):
        assert np.array_equal(r["codes"][:, r["arms"].tolist().index(k)], data[k])
    keys = {k: data[k] for k in ("previous", "truth", "R", "E")}
    save(
        DEST / (g + ".npz"),
        **keys,
        t=r["t"],
        asset=r["asset"],
        assets=r["assets"],
        tags=np.array(TAGS),
        p=np.column_stack([data["p__" + k] for k in TAGS]),
        nll=np.column_stack([data["ipd__" + k] for k in TAGS]),
    )
    save(
        DEST / (g + "-seeds.npz"),
        order=np.array(ORDERS),
        seeds=np.stack([data["seeds__" + k] for k in ORDERS], axis=2),
    )
    with (DEST / (g + "-distribution.csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "month", "metric", "reader", "n", "mean"])
        w.writerows(stats)


def load(g):
    with np.load(DEST / (g + ".npz")) as f:
        z = dict(f)
    with np.load(DEST / (g + "-seeds.npz")) as f:
        assert f["order"].tolist() == list(ORDERS)
        seeds = f["seeds"].astype("d")
    assert z["tags"].tolist() == list(TAGS)
    assert np.allclose(z["p"][:, : len(ORDERS)], seeds.mean(1), atol=2.0e-6)
    d = dict(zip(TAGS, z["p"].astype("d").T))
    x = d["X"]
    for arm in ("T0", "W", "S", "C", "D", "R", "V", "E"):
        d["M" + {"W": "", "T0": "0"}.get(arm, arm)] = (3 * x + d[arm]) / 4
    for blend, aux in (("original", "full"), ("original0", "plain")):
        d[blend] = (3 * d["continuous"] + d[aux]) / 4
    return z, d, seeds


def read(g):
    z, p, seeds = load(g)
    event = z["truth"] > 1
    clock = z["t"].astype("datetime64[s]").astype("datetime64[M]")
    meta = dict(
        assets=z["assets"].tolist(),
        n=len(event),
        hours=len(np.unique(z["t"])),
        months=np.unique(clock).astype("U").tolist(),
        events=int(event.sum()),
    )
    cal = Calendar(meta, z, 168)
    brier = {k: (a - event) ** 2 for k, a in p.items()}
    each = {k: v for k, v in zip(ORDERS, seeds.transpose(2, 0, 1))}
    for arm in ("T0", "W"):
        each["M0" if arm == "T0" else "M"] = (3 * each["X"] + each[arm]) / 4
    nll = dict(zip(TAGS, z["nll"].astype("d").T))

    def compare(a, b):
        result = cal.paired(brier[a], brier[b])
        detail = result.pop("blocks")["168"]
        result.update(ci=detail["percent"], p=detail["p"])
        if a in each and b in each:
            error = lambda k: np.square(each[k] - event[:, None]).sum(0)
            result["seed_gains"] = (100 * (1 - error(a) / error(b))).tolist()
        if a in nll and b in nll:
            l = cal.paired(nll[a], nll[b])
            result.update(next_gain=l["percent"], next_ci=l["blocks"]["168"]["percent"])
        by_market = {}
        for i, name in enumerate(meta["assets"]):
            take = z["asset"] == i
            if not take.any():
                continue
            la = float(brier[a][take].sum())
            lb = float(brier[b][take].sum())
            by_market[name] = dict(
                n=int(take.sum()),
                events=int(event[take].sum()),
                model=la,
                reference=lb,
                gain=100 * (1 - la / lb) if lb > 0 else None,
            )
        result["by_market"] = by_market
        return result

    vals = {k: compare(*k.split("/")) for k in (*MAIN, *EXTRA)}
    return dict(
        meta=meta,
        scores={k: float(v.mean()) for k, v in brier.items()},
        nll={k: float(v.mean()) for k, v in nll.items()},
        pairs=vals,
    )


def run():
    report = {g: read(g) for g in GROUPS}
    rows = [max(c["pairs"][k]["p"] for c in report.values()) for k in MAIN]
    joint = {}
    for k, p in zip(MAIN, holm(rows)):
        ci = [c["pairs"][k]["ci"] for c in report.values()]
        joint[k] = dict(
            holm=p,
            improves=p < 0.05 and all(v[0] > 0 for v in ci),
            declines=p < 0.05 and all(v[1] < 0 for v in ci),
        )
        print(k, *(round(c["pairs"][k]["percent"], 4) for c in report.values()), "p", round(p, 5))
    return dict(groups=report, joint=joint)


def write(results):
    (DEST / "report.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
    with (DEST / "pairs.csv").open("w", newline="") as f:
        reader = csv.writer(f)
        reader.writerow(
            [
                "group",
                "pair",
                "n",
                "left",
                "right",
                "gain_pct",
                "lo",
                "hi",
                "p",
                "holm",
                "wins",
                "assets",
                "months_won",
                "next_nll_gain_pct",
            ]
        )
        for g, q in results["groups"].items():
            for k, r in q["pairs"].items():
                reader.writerow(
                    [
                        g,
                        k,
                        r["n"],
                        r["model"],
                        r["reference"],
                        r["percent"],
                        *r["ci"],
                        r["p"],
                        results["joint"].get(k, {}).get("holm", ""),
                        r["wins"],
                        r["assets"],
                        sum(v > 0 for v in r["monthly"]),
                        r.get("next_gain", ""),
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", action="store_true")
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    if a.pack:
        for group in GROUPS:
            pack(group)
    results = run()
    if a.save:
        write(results)
