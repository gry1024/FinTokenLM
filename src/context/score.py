"""Out-of-month evaluation of calibrated 5 and 10 bit lookups.

The contexts and the question are chosen before a query. A reader knows
neither the continuous market history nor the sender's prediction network.
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from context.readout import TASKS, PATH, PERIODS, ALL
from study.stats import write, holm, paired, decisive
from study.market_results import detail, metrics, summary
from engine.market import CACHE

PRIMARY = {"risk": ("past", "past+shape", "past+ratio"), "speed": ("n", "n+shape", "n+n6", "n+count")}


def panel(part, role, suffix=""):
    periods = PERIODS if part == "history" else [part]
    arrays = {}
    for i, period in enumerate(periods):
        with np.load(PATH / period / (role + suffix + ".npz")) as z:
            for k in z.files:
                if k == "assets":
                    if i and not np.array_equal(assets, z[k]):
                        raise ValueError("asset order")
                    assets = z[k]
                else:
                    arrays.setdefault(k, []).append(z[k])
            arrays.setdefault("period", []).append(np.repeat(i, len(z["t"])))
    return dict(assets=assets, months=periods, **{k: np.concatenate(v) for k, v in arrays.items()})


def workload(t, p, r, y, count=2):
    def select(q):
        out = np.zeros_like(y, dtype=bool)
        ix = np.argsort(-q, axis=1, kind="stable")[:, :count]
        np.put_along_axis(out, ix, True, axis=1)
        return out

    high, ref = select(p), select(r)
    add = high & ~ref
    drop = ~high & ref
    target = y > 1.0
    hits = (add & target).sum(1)
    loss = (drop & target).sum(1)
    return dict(
        changes=add.sum(),
        hours=add.any(1).sum(),
        better=(hits > loss).sum(),
        worse=(hits < loss).sum(),
        added=hits.sum(),
        lost=loss.sum(),
        net=hits.sum() - loss.sum(),
        all_hits=(high & target).sum(),
        reference_hits=(ref & target).sum(),
        by_asset=(add & target).sum(0) - (drop & target).sum(0),
        full_pairs=paired(count - (high & target).sum(1), count - (ref & target).sum(1), t),
    )


def compare(a, b, y, d):
    t = d["t"]
    x, r = [(p.astype("d") - (y > 1.0)) ** 2 for p in (a, b)]
    return dict(
        brier=detail(x, r, d),
        top=workload(t, a, b, y),
        alert10=decisive(a, b, y, 10.0, 1.0),
        alert20=decisive(a, b, y, 10.0, 0.5),
    )


def tests(d, task):
    state, j, cut = TASKS[task]
    y = d["y"][:, :, j] / cut
    scene = {**d, "y": y}
    pred = {k.split("__")[1]: v for k, v in d.items() if k.startswith(task + "__")}
    arm = state + "+word"
    base = pred[arm]
    summary_ = {k: summary(v, scene, metrics(v, scene)) for k, v in pred.items()}
    comparisons = {k: compare(base, pred[k], y, scene) for k in pred if k != arm}
    primary = [comparisons[k]["brier"] for k in PRIMARY[task]]
    for z, adj in zip(primary, holm([x["blocks"]["168"]["p"] for x in primary])):
        z["holm"] = adj
    sensitivity = {}
    for n in [0, 32, 512]:
        rates = {k.split("__")[1]: v for k, v in d.items() if k.startswith(f"{task}_{n}__")}
        sensitivity[str(n)] = {k: float(((q - (y > 1)) ** 2).mean()) for k, q in rates.items()}
    return dict(
        count=y.size,
        events=int((y > 1).sum()),
        rate=float((y > 1).mean()),
        models=summary_,
        pairs=comparisons,
        primary=arm,
        priors=sensitivity,
    )


def groups(d):
    # Use the one level per fold whose training center is closest to log(1) = 0.
    samples = np.zeros_like(d["word"], dtype=bool)
    centers = []
    for j, period in enumerate(d["months"]):
        with np.load(PATH / period / "past.npz") as z:
            i = int(np.argmin(np.abs(z["centers"])))
            limits = np.exp(z["cuts"][i - 1 : i + 1])
        centers.append(dict(period=period, id=i, low=limits[0], high=limits[1]))
        samples |= (d["period"][:, None] == j) & (d["past"] == i)
    groups = []
    for i in range(4):
        m = samples & (d["word"] // 8 == i)
        groups.append(
            dict(
                id=i,
                n=m.sum(),
                events=(d["y"][:, :, 0][m] > 1).sum(),
                forecast=float(d["risk__past+word"][m].mean()) if m.any() else None,
                actual=float((d["y"][:, :, 0][m] > 1).mean()) if m.any() else None,
            )
        )
    return dict(centers=centers, groups=groups)


def run(part, role):
    d = panel(part, role)
    out = dict(assets=d["assets"], months=d["months"], groups=groups(d))
    print(part, role, out["groups"]["groups"], flush=True)
    for name in TASKS:
        out[name] = z = tests(d, name)
        print(name, z["count"], z["events"], flush=True)
        keys = list(PRIMARY[name]) + (
            ["word", "past+vol", "past+risk", "past+long", "past+acceleration"]
            if name == "risk"
            else ["word", "n+past", "n+rush"]
        )
        for k in keys:
            row = z["pairs"][k]
            q = row["brier"]
            lo, hi = q["blocks"]["168"]["percent"]
            print(
                k,
                "brier %.6f vs %.6f, %.3f [%.3f, %.3f]"
                % (q["model"], q["reference"], q["percent"], lo, hi),
                "wins",
                q["wins"],
                q["month_wins"],
                "top +",
                row["top"]["net"],
                "units",
                row["alert10"]["saved"],
                row["alert20"]["saved"],
                flush=True,
            )
    write(PATH / f"{part}-{role}.json", out)


if __name__ == "__main__":
    for p in ["history", "blind"]:
        for r in ["client", "sender"]:
            run(p, r)
