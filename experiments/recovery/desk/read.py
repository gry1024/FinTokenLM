"""Group already-raised alarms into fixed desks. No new model training or network."""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import os
from pathlib import Path
import sys

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
from proof.read import Calendar, holm, load
from recovery.schedule.calibrate import dataset, recalibrate, PANELS

READERS = ("v1_word", "v1_base", "direct_word", "direct_base", "direct_raw", "direct_ratio",
           "gru_word", "gru_base", "gru_raw")
PAIRS = (("v1_word", "v1_base"), ("v1_word", "direct_word"), ("v1_word", "direct_raw"),
         ("direct_word", "direct_base"), ("direct_word", "direct_ratio"),
         ("direct_word", "direct_raw"), ("gru_word", "gru_base"), ("gru_word", "gru_raw"))


def stamp(t):
    return str(np.datetime64(int(t), "s"))[:16]


def coverage(group):
    """Scoring mask only. At a data interruption up to two at-risk origins have no labels."""
    meta, c = load(group)
    valid = np.unique(c["t"]).astype("i8")
    starts = np.array(meta["months"], "datetime64[M]")
    first, end = np.array([starts.min(), starts.max() + 1]).astype("datetime64[s]").astype("i8")
    tick = np.arange(first, end, 3600)
    stops = {}
    for a, name in enumerate(meta["assets"]):
        ts = c["t"][c["asset"] == a]
        if len(ts) and ts[-1] < valid[-1]:
            for t in np.intersect1d(int(ts[-1]) + np.array([3600, 7200]), valid):
                stops.setdefault(int(t), []).append(name)
    return tick, len(valid), stops


def panel(group, readers):
    tick, count, stops = coverage(group)
    z, raw = dataset(group)
    t, lower, d = z["t"], z["lower"], z["d"]
    name = z["assets"][z["asset"]]
    order = np.lexsort((name, -z["previous"], -lower, t))
    ix = order[~np.isin(t[order], list(stops))]
    q = {k: recalibrate(t, lower, d, raw[k])[0][ix] for k in readers}
    rows = dict(t=t[ix], name=name[ix], lower=lower[ix], previous=z["previous"][ix], d=d[ix], q=q)
    # Optional descriptive split. No decisions or losses depend on these realized flags.
    source = HERE.parents[2] / "site/data/schedule" / (group + ".js")
    if source.is_file():
        fields = json.loads(source.read_text().split("=", 1)[1].strip().rstrip(";"))["columns"]
        blob = gzip.decompress(base64.b64decode(fields["active"]["bytes"]))
        raw_order = np.argsort(z["original"])[ix]
        rows["flags"] = np.frombuffer(blob, dtype="u1").reshape(-1, 12)[raw_order]
        assert np.array_equal((rows["flags"] * np.arange(1, 13)).max(1), rows["d"])
    fact = dict(eligible_hours=count, excluded_hours={stamp(s): names for s, names in sorted(stops.items())},
                excluded_alarm_rows=len(t) - len(ix), alarms=len(ix), hours=len(np.unique(t[ix])))
    return tick, rows, fact


def bundles(t, k):
    rank = np.arange(len(t))
    first = np.r_[True, t[1:] != t[:-1]]
    offset = rank - np.maximum.accumulate(first * rank)
    start = np.flatnonzero(offset % k == 0) if k else np.flatnonzero(first)
    sizes = np.diff(np.r_[start, len(t)])
    owner = np.repeat(np.arange(len(start)), sizes)
    return start, sizes, owner


def allocate(q, start, rule):
    # Only issue-time probabilities enter the one-shot staffing decision.
    joint = (np.add if rule == "sum" else np.maximum).reduceat(q, start, axis=0)
    return (joint > .2 + 1e-10).sum(1), joint


def account(d, start, owner, stay, flags=None):
    required = np.maximum.reduceat(d, start)
    missed = 5 * np.maximum(0, d - stay[owner])
    uncovered = np.add.reduceat(missed, start)
    early = 5 * np.maximum(0, required - stay)
    idle = 5 * np.maximum(0, stay - required)
    cost = idle + 4 * uncovered
    bill = dict(planned=5 * stay, released=60 - 5 * stay, idle=idle, short_seat=early,
                missed=uncovered, cost=cost, saved=5 * (12 - required) - cost,
                cut=stay < 12, early=early > 0,
                missed_alarms=np.add.reduceat((missed > 0).astype(int), start),
                missed_15=np.add.reduceat((missed >= 15).astype(int), start))
    if flags is not None:
        covered = stay[:, None] >= np.arange(1, 13)
        high = np.add.reduceat(flags, start, axis=0)
        bill.update(high_checks=high.sum(1), missed_high=(high * ~covered).sum(1),
                    quiet_checks=((high == 0) & covered).sum(1))
    return bill


class Weeks:
    """Net cost per alarm hour, including the contribution from genuinely shared seats."""
    def __init__(self, tick, times, size):
        self.h = ((times - tick[0]) // 3600).astype(int)
        self.size = size
        self.n = len(np.unique(self.h))
        zeros = np.zeros(len(tick), dtype=int)
        rows = dict(t=tick, asset=zeros, previous=zeros)
        self.clock = Calendar(dict(hours=len(tick), assets=["desk"]), rows, 168)
        self.den = self.clock.resample((np.bincount(self.h, minlength=len(tick)) > 0).astype(float))

    def compare(self, benefit):
        out = {}
        for prefix, value in (("", benefit), ("shared_", benefit * (self.size >= 2))):
            hourly = np.bincount(self.h, weights=value, minlength=self.clock.n)
            draws = self.clock.resample(hourly) / self.den
            mean = float(hourly.sum() / self.n)
            lo, hi = np.quantile(draws, [.025, .975])
            p = (1 + int((abs(draws - mean) >= abs(mean)).sum())) / (1 + len(draws))
            out.update({prefix + k: v for k, v in dict(total=int(hourly.sum()), per_hour=mean,
                                                       low=float(lo), high=float(hi), p=p).items()})
        return out


def seat(r, start, size, i, model, joint, stay, bill):
    sl = slice(start[i], start[i] + size[i])
    return dict(utc=stamp(r["t"][start[i]]), reader=model, markets=r["name"][sl].tolist(),
                previous=r["previous"][sl].tolist(), lower=r["lower"][sl].tolist(),
                q=r["q"][model][sl].tolist(), joint=joint[i].tolist(), stay=int(stay[i] * 5),
                checks=r["flags"][sl].tolist() if "flags" in r else None,
                actual_minutes=(5 * r["d"][sl]).tolist(), bill={k:int(v[i]) for k, v in bill.items()})


def run(group, cap, tick, r, examples):
    start, size, owner = bundles(r["t"], cap)
    times = r["t"][start]
    clock = Weeks(tick, times, size)
    full = account(r["d"], start, owner, np.full(len(start), 12), r.get("flags"))
    common = dict(group=group, cap=cap or "all")
    details = []
    differences = []
    for rule in (("sum",) if cap == 1 else ("sum", "max")):
        results = {"all": full}
        for name, q in r["q"].items():
            stay, joint = allocate(q, start, rule)
            bill = results[name] = account(r["d"], start, owner, stay, r.get("flags"))
            if name == "v1_word" and cap == 2 and rule == "sum":
                for sign, condition in (("gain", bill["saved"] > 0), ("loss", bill["saved"] < 0)):
                    eligible = np.flatnonzero((size == 2) & condition)
                    if len(eligible):
                        examples[sign] = seat(r, start, size, eligible[0], name, joint, stay, bill)
        for key, bill in results.items():
            row = dict(**common, rule=rule, model=key, hours=clock.n, seats=len(size),
                       shared=int((size >= 2).sum()), demand=int(5 * r["d"].sum()))
            row.update({k: int(v.sum()) for k, v in bill.items()})
            row.update({"shared_" + k: int(v[size >= 2].sum()) for k, v in bill.items()})
            details.append(row)
        for a, b in [(name, "all") for name in READERS] + list(PAIRS):
            delta = results[b]["cost"] - results[a]["cost"]
            stats = clock.compare(delta)
            differences.append(dict(**common, rule=rule, candidate=a, reference=b, **stats))
    return details, differences


def dump(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def correct(diff):
    primary = {}
    for b in ("all", "v1_base"):
        rows = [v for v in diff if v["group"] in ("cohort", "early", "transfer")
                and v["cap"] == 2 and v["rule"] == "sum"
                and v["candidate"] == "v1_word" and v["reference"] == b]
        if len(rows) != 3:
            return {}
        primary[b] = dict(p_max=max(r["p"] for r in rows), low=min(r["low"] for r in rows))
    for v, adj in zip(primary.values(), holm([v["p_max"] for v in primary.values()])):
        v.update(holm=adj, passed=bool(adj < .05 and v["low"] > 0))
    return primary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", nargs="?", choices=(*PANELS, "prior"))
    p.add_argument("--out", type=Path, help="save costs.csv, contrasts.csv and cases.json")
    p.add_argument("--at", help="one UTC hour, e.g. 2025-12-05T09:00")
    p.add_argument("--cap", choices=("1", "2", "4", "all"), default="2")
    p.add_argument("--rule", choices=("sum", "max"), default="sum")
    p.add_argument("--model", choices=READERS, default="v1_word")
    a = p.parse_args()
    if a.at and not a.group:
        p.error("choose a group for --at")
    rows, pairs, facts = [], [], {}
    for group in ([a.group] if a.group else PANELS):
        tick, r, fact = panel(group, [a.model] if a.at else READERS)
        if a.at:
            cap = 0 if a.cap == "all" else int(a.cap)
            start, size, owner = bundles(r["t"], cap)
            stay, joint = allocate(r["q"][a.model], start, a.rule)
            bill = account(r["d"], start, owner, stay, r.get("flags"))
            ids = np.flatnonzero(r["t"][start] == int(np.datetime64(a.at, "s").astype(int)))
            if not len(ids):
                print("该时点不在可结算的报警班次中")
            for i in ids:
                print(json.dumps(seat(r, start, size, i, a.model, joint, stay, bill), indent=1))
            return
        facts[group] = fact
        print(group, fact["alarms"], "alarms", fact["hours"], "desk hours", flush=True)
        for cap in (1, 2, 4, 0):
            out, comp = run(group, cap, tick, r, fact)
            rows.extend(out)
            pairs.extend(comp)
            for v in comp:
                if v["rule"] == "sum" and v["candidate"] == "v1_word":
                    print(f'{str(v["cap"]):>3} vs {v["reference"]:12} {v["per_hour"]:+.3f} '
                          f'[{v["low"]:+.3f},{v["high"]:+.3f}]  shared total {v["shared_total"]:+d}')
    facts["primary"] = correct(pairs)
    print("primary", facts["primary"])
    if a.out:
        a.out.mkdir(exist_ok=True, parents=True)
        dump(a.out / "costs.csv", rows)
        dump(a.out / "contrasts.csv", pairs)
        (a.out / "cases.json").write_text(json.dumps(facts, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
