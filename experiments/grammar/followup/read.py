"""Recompute the paired estimates from hourly loss totals. Only NumPy is needed."""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from proof.read import Calendar, test, holm

GROUPS = ("cohort","early")
NEW = ("last/ipd", "bag/last", "slope/last")
FAMILIES = (NEW, ("slope/bag","slope/shuffle"),
            ("low_slope/low_bag", "low_slope/low_shuffle", "low_slope/low_last"),
            ("order_next/order_bag","order_next/order_random","order_next/order_positions"))


def summarize(data):
    t, counts = data.pop("t"), data.pop("n")
    # Each row already sums its complete cross-section. Counts keep each
    # market-hour equally weighted, including months with partial coverage.
    z = dict(t=t, asset=np.zeros(len(t)), previous=np.zeros(len(t)))
    clock = Calendar(dict(hours=len(t),assets=["all"]), z,168)
    n = int(counts.sum())
    weight = clock.resample(counts)
    pairs = {}
    for family in FAMILIES:
        for key in family:
            a,b = (data[k] for k in key.split("/"))
            delta = b-a
            draw = clock.resample(delta)
            _, p = test(draw/weight, delta.sum()/n)
            lo, hi = np.quantile(100*draw/clock.resample(b), [.025,.975])
            pairs[key] = dict(gain=100*delta.sum()/b.sum(),lo=lo,hi=hi,p=p)
        for key,q in zip(family,holm([pairs[k]["p"] for k in family])):
            pairs[key]["holm"] = q
    return dict(n=n,brier={k:v.sum()/n for k,v in data.items()},pairs=pairs)


def main():
    out = {}
    with np.load(HERE/"hourly.npz") as archive:
        for group in GROUPS:
            d = {k.split("__",1)[1]:archive[k] for k in archive.files if k.startswith(group+"__")}
            out[group] = summarize(d)
    joint = {k:dict(p=max(out[g]["pairs"][k]["p"] for g in GROUPS)) for k in NEW}
    for k,q in zip(NEW,holm([v["p"] for v in joint.values()])):
        joint[k].update(holm=q,passed=bool(q<.05 and all(out[g]["pairs"][k]["lo"]>0 for g in GROUPS)))
    out["joint"] = joint
    text = json.dumps(out,indent=1,allow_nan=False)+"\n"
    if "--emit" in sys.argv:
        (HERE/"summary.json").write_text(text,encoding="utf8")
    print(text, end="")


if __name__ == "__main__":
    main()
