"""Independent replay of the later, locked comparisons from the portable rows.

No calls to the trainers or quote service. Requires Python 3.11 and NumPy.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from proof.read import load, export, Calendar, holm
from recovery.read import observations, paired


def compare(clock, a, b, y):
    target = y > 1
    v = clock.paired((a - target) ** 2, (b - target) ** 2)
    left, right = a >= 0.2, b >= 0.2
    extra = left.astype(int) - right.astype(int)
    saving = extra * (5 * target - 1)
    ci = clock.paired(np.zeros(len(y)), saving)["blocks"][str(clock.block)]["absolute"]
    v["work"] = dict(
        checks=int(extra.sum()),
        added=int((target & left & ~right).sum()),
        lost=int((target & right & ~left).sum()),
        saved=int(saving.sum()),
        per1000_ci=np.round(np.asarray(ci) * 1000, 4).tolist(),
    )
    return v


def print_result(name, v):
    ci = v["blocks"]["168"]
    lo, hi = ci["percent"]
    print(
        f"{name:18} {v['model']:.8f}  {v['reference']:.8f}  "
        f"{v['percent']:+.4f}% [{lo:+.4f}, {hi:+.4f}]  p={ci['p']:.6f}  "
        f"{v['wins']}/{v['assets']}"
    )
    if "work" in v:
        print("  ", v["work"])


def replay(group, args):
    m, z = load(group)
    if args.csv:
        export(args.csv, m, z, args.asset, args.sample)
    print(f"\n{group}   {m['n']:,} market hours   {(z['y'] > 1).sum():,} events")
    clock = Calendar(m, z, 168)
    p = {k[3:]: v.astype(float) for k, v in z.items() if k.startswith("p__")}
    direct = [
        ("word", "base"),
        ("word", "ratio"),
        ("raw_word", "raw"),
        ("word", "raw"),
        ("word", "candle"),
    ]
    tests = {}
    for a, b in direct:
        key = a + "/" + b
        tests[key] = compare(clock, p[a], p[b], z["y"])
        print_result(key, tests[key])
    if group == "transfer":
        obs = observations(group)
        high = paired(obs, obs["v1_word.crps"], obs["v1_base.crps"])
        print_result("high CRPS", high)
        four = list(tests.values())[:3] + [high]
        print(
            "  Holm: first three + high CRPS", np.round(holm([x["blocks"]["168"]["p"] for x in four]), 6)
        )

    def blend(name):
        return 0.75 * p["raw"] + 0.25 * p[name]

    primary = []
    for name in ("raw", "base", "repeat", "shape", "ratio", "soft"):
        v = compare(clock, blend("word"), blend(name), z["y"])
        print_result("mix vs " + name, v)
        primary.append(v["blocks"]["168"]["p"])
    return primary[:4]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", choices=("transfer", "prior"))
    parser.add_argument("--csv")
    parser.add_argument("--sample", type=int)
    parser.add_argument("--asset")
    args = parser.parse_args()
    if args.csv and not args.group:
        parser.error("select a single group for --csv")
    groups = (
        [args.group]
        if args.group
        else [g for g in ("transfer", "prior") if (ROOT / "data/proof" / "data" / (g + ".js")).exists()]
    )
    p = np.array([replay(g, args) for g in groups])
    print(" AND ".join(groups), "Holm: 75/25 vs X, IPD, X', shape", np.round(holm(p.max(axis=0)), 6))
    if len(groups) < 2:
        print("One group alone cannot confirm the two-panel criterion.")
