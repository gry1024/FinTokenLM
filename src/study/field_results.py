"""Evaluate signed-in-time forecasts and generate the public settlement ledger.

The real-time study has a single daily path. Scores are descriptive. We never
bootstrap hundreds of partly overlapping windows as independent repetitions.
"""

from __future__ import annotations
import argparse, csv, gzip, time, sys
from pathlib import Path
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import ROOT, GATE, iso
from engine.codec import AT, GRID, quantile
from study.record import Observation, Trial
from study.stats import scores, decisive, operative, top, write, calibration
from study.generative import evaluate
from study.monitor import WORDS, MAIN, PAIRED

RISK = [
    "past",
    "past+word",
    "past+shape",
    "past+vol",
    "past+ratio",
    "past+risk",
    "past+long",
    "word",
    "vol",
]
SPEED = ["n", "n+word", "n+shape", "n+count", "n+n6", "word", "count"]
BANDS = ("word", "base")


def case(z, obs):
    """Errors of a single time-stamped scenario forecast and both input ablations."""
    out = {}
    for k in BANDS:
        calc = evaluate(z[k + "_ar_samples"], obs["levels"])
        out[k + "_ar"] = calc
    return out


def assess(entries, ar, target, event, p_only=False, previous=None):
    n = len(target)
    if not n:
        return dict(n=0)
    scans = {}
    for key, yhat in entries.items():
        z = np.asarray(yhat)
        s = z[..., AT] if z.ndim == 3 else z
        raw = scores(z, target)
        d = {k: float(x.mean()) for k, x in raw.items()}
        d.update(p=float(s.mean()), top2=int(top(s, target).sum()), ece=calibration(s, target)["ece"])
        if key in ar:
            vals = ar[key]
            d.update({k: float(np.mean(x)) for k, x in vals.items()})
        for threshold, eff in (("10", 1.0), ("20", 0.5)):
            rule = operative(s, target, 10.0, eff)
            d[threshold] = {k: float(np.sum(v)) for k, v in rule.items()}
        scans[key] = d
    return dict(
        steps=n, n=target.size, hits=int(event.sum()), observed=float(event.mean()), models=scans
    )


def fields(trial):
    if trial.key == "language":
        return WORDS
    if trial.key == "r8":
        return ["trade", "revision", "unbinned"]
    if trial.key == "changes":
        return trial.cfg["variants"]
    if trial.key == "context":
        return ["risk__" + k for k in RISK] + ["speed__" + k for k in SPEED]
    return MAIN if trial.source.folder.name == "live" else PAIRED


def entry(trial, t, obs):
    names = fields(trial)
    if trial.key == "r8":
        z = trial.data(t, names[1:])
        with np.load(trial.source.folder / f"pred/{t}.npz") as v:
            z["trade"] = v["trade"]
    elif trial.key == "language":
        z = trial.data(t)
    else:
        z = trial.data(t, names)
    row = {k: z[k] for k in names}
    code = {}
    if trial.key == "language":
        for arm in BANDS:
            row[arm + "_ar"] = z[arm + "_ar_prob"]
        code = {k: z["context"][:, -1, i] for i, k in enumerate(("I", "P", "D", "W"))}
    if trial.key == "changes":
        code = trial.data(t, ["code__delta", "code__order"])
    if trial.key == "context":
        code = trial.data(t, ["past", "word", "n", "vol", "shape"])
    metrics = case(z, obs) if trial.key == "language" and obs is not None else {}
    return row, metrics, code


def settle(trial, times, observed):
    records = []
    for t in times:
        obs = observed(t) if t in trial.ready else None
        rows, metric, code = entry(trial, t, obs)
        records.append(
            dict(origin=t, real=obs, call=trial.issued[t], entries=rows, code=code, ar=metric)
        )
    return records


def combine(rows):
    out = []
    for row in rows:
        if row["real"] is not None:
            out.append(row)
    return out


def group(records, task="risk"):
    use = combine(records)
    if not use:
        return dict(n=0)
    speed = task == "speed"
    target = np.stack([r["real"]["ratio"] / 1.75 if speed else r["real"]["y"] for r in use])
    event = target > 1.0
    entries = {}
    for k in use[0]["entries"]:
        if "__" in k and not k.startswith(task + "__"):
            continue
        entries[k.split("__")[-1]] = np.stack([x["entries"][k] for x in use])
    ar = {}
    for k, metric in use[0]["ar"].items():
        ar[k] = {v: np.stack([x["ar"][k][v] for x in use]) for v in metric}
    return assess(entries, ar, target, event)


def paired_runs(a, b):
    """Align market sets at matching times. Their top-two tasks are separate."""
    left = {x["origin"]: x for x in combine(a)}
    right = {x["origin"]: x for x in combine(b)}
    rows = []
    for t in sorted(left.keys() & right.keys()):
        v = left[t]
        w = right[t]
        merge = lambda k: {i: np.concatenate([v[k][i], w[k][i]]) for i in v[k]}
        rows.append(dict(origin=t, real=merge("real"), entries=merge("entries"), ar={}))
    return rows


def portable(trial, records, path):
    if not records:
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        stream = csv.writer(f)
        head = records[0]
        stream.writerow(
            [
                "origin_utc",
                "issued_ms",
                "observed_ms",
                "asset",
                "non_overlapping_hour",
                "gate_bp",
                "rv_bp",
                "up_bp",
                "trades",
                "activity_ratio",
                "above",
                "accelerated",
                *head["code"],
                *["p_" + k for k in head["entries"]],
            ]
            + (
                ["p_up_word_ar", "p_up_base_ar", "q90_word_bp", "q90_base_bp"]
                if trial.key == "language"
                else []
            )
        )
        for r in records:
            t = r["origin"]
            a = r["real"]
            obs = trial.source.actual[t] if a is not None else None
            params = (
                trial.data(t, ["word_ar_up", "base_ar_up", "word_ar_totals", "base_ar_totals"])
                if trial.key == "language"
                else {}
            )
            for j, s in enumerate(trial.assets):
                actuals = (
                    [""] * 6
                    if a is None
                    else [
                        float(a["rv"][j]),
                        float(a["net"][j]),
                        int(a["count"][j]),
                        float(a["ratio"][j]),
                        int(a["y"][j] > 1.0),
                        int(a["ratio"][j] > 1.75),
                    ]
                )
                p = [float(x[j, AT] if x.ndim == 2 else x[j]) for x in r["entries"].values()]
                extra = []
                if params:
                    extra = [float(params[k + "_ar_up"][j]) for k in BANDS] + [
                        float(params[k + "_ar_totals"][j, 0, 5]) * trial.source.scales[j, 0]
                        for k in BANDS
                    ]
                stream.writerow(
                    [
                        iso(t),
                        r["call"]["issued_ms"],
                        obs["asof_ms"] if obs else "",
                        s,
                        int(t % 3600 == 0),
                        trial.source.gates[j],
                        *actuals,
                        *[int(x[j]) for x in r["code"].values()],
                        *p,
                        *extra,
                    ]
                )


def tables(records, context=False):
    out = {}
    for title, rows in [("hour", [r for r in records if r["origin"] % 3600 == 0]), ("all", records)]:
        out[title] = group(rows)
        if context:
            out["speed_" + title] = group(rows, "speed")
    return out


def run(root=ROOT, folder=None, until=None, audit=False, brief=True):
    until = until or int(time.time())
    result = dict(cutoff=until, sessions={}, common={})
    common = {"context": [], "changes": []}
    for group_name, subsets in [
        ("live", ["language", "context", "changes", "", "r8"]),
        ("pair", ["context", "changes", ""]),
    ]:
        s = Observation(root / group_name)
        observed = lru_cache(None)(s.realized)
        for which in subsets:
            if not (s.folder / which / "spec.json").exists():
                continue
            name = group_name + ("_" + which if which else "")
            trial = Trial(s, which, until)
            summary = trial.summary()
            if audit:
                summary["chain"] = trial.reconcile(files=True)
            records = settle(trial, trial.valid, observed)
            stats = tables(records, which == "context")
            result["sessions"][name] = {**summary, **stats}
            if which in common:
                common[which].append(records)
            if folder is not None:
                portable(trial, records, folder / (name + ".csv.gz"))
            if brief:
                print(
                    name,
                    summary["sealed"],
                    summary["settled"],
                    summary["main_mature"],
                    "hours",
                    stats["hour"]["n"],
                    flush=True,
                )
    for key, (a, b) in [(k, q) for k, q in common.items() if len(q) == 2]:
        joint = paired_runs(a, b)
        z = tables(joint, key == "context")
        # Top-two lists over 32 assets are different from two sets of two.
        for section in z.values():
            for d in section.get("models", {}).values():
                d.pop("top2", None)
        result["common"][key] = z
    if folder is not None:
        write(folder / "scores.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path)
    p.add_argument("--until", type=int)
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    run(a.root, a.out, a.until, a.audit)
