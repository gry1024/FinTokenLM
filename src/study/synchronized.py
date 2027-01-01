"""Re-run the venue protocol with the extra price reference actually present.

The original archived run indexed s[-1] for j=299. It has a separate output
directory, preserving the original numbers and code for comparison.
"""

from __future__ import annotations
import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from study import venues
from study.stats import write


def synchronized_mask(bad, idx, history=300):
    total = np.r_[0, np.cumsum(bad, dtype=np.int64)]
    can = (idx >= history) & (idx + 14 <= len(bad))
    valid = np.zeros_like(can)
    i = idx[can]
    valid[can] = (total[i + 14] - total[i - history]) == 0
    return valid


def audit():
    old = venues.DEST
    corrected = old.with_name("synchronized")
    with open(old / "summary.json") as fh:
        before = json.load(fh)
    venues.DEST = corrected
    venues.intervals = synchronized_mask
    venues.run()
    after = json.loads((corrected / "summary.json").read_text())
    diff = dict(before=before["kept"], after=after["kept"], trials={})
    for name in after["experiments"]:
        b = before["experiments"][name]
        a = after["experiments"][name]
        details = {}
        with np.load(old / (name + ".npz")) as x, np.load(corrected / (name + ".npz")) as y:
            same = y["valid"] & x["valid"]
            change = y["valid"] != x["valid"]
            details["changed_hours"] = x["t"][change.any(1)]
            details["removed"] = np.sum(~y["valid"] & x["valid"])
            details["added"] = np.sum(y["valid"] & ~x["valid"])
            details["largest_difference"] = max(
                np.max(abs(y[k][same] - x[k][same])) for k in x.files if k.startswith("p__")
            )
        for pair in ("mean/local", "word/mean", "word/byte"):
            details[pair] = [j["pairs"][pair]["brier"]["percent"] for j in (b, a)]
        diff["trials"][name] = details
    write(corrected / "correction.json", diff)


if __name__ == "__main__":
    audit()
