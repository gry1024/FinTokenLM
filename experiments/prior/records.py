"""Pack the new panels as portable rows in the same format as proof/data."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from prior.obtain import EVAL
from cohort.panel import periods
from cohort.results import data, V1, SAME
from proof.build import select, pack

ROOT = Path(__file__).resolve().parents[2]


def build(group):
    months = EVAL if group == "prior" else periods(group)
    cols = {}
    n_clock = 0
    for m in months:
        base = data(group, m, "context")
        mask = np.isfinite(base["y"])
        index, asset = np.nonzero(mask)
        if m == months[0]:
            assets = base["assets"].tolist()
        if assets != base["assets"].tolist():
            raise ValueError("roster changed")
        n_clock += len(base["t"])
        columns = dict(
            t=base["t"][index].astype("u4"),
            asset=asset.astype("u1"),
            y=base["y"][mask],
            previous=base["previous"][mask],
        )
        for task, names in [("v1", V1), ("same", SAME), ("opinion_repeat", ("repeat",))]:
            keys = ["p__" + k for k in names]
            if task == "v1":
                keys.extend(["ipd__word", "ipd__base"])
            columns.update(select(base, data(group, m, task), mask, keys))
        for k, v in columns.items():
            cols.setdefault(k, []).append(v)
    count = sum(len(v) for v in cols["t"])
    meta = dict(
        group=group,
        assets=assets,
        months=months,
        hours=n_clock,
        n=count,
        columns={k: pack(np.concatenate(values)) for k, values in cols.items()},
    )
    content = json.dumps(meta, separators=(",", ":"), allow_nan=False)
    p = ROOT / "data/proof/data" / (group + ".js")
    p.write_text('globalThis.QData["observations/' + group + '"]=' + content + ";\n")
    print(p, count, p.stat().st_size)


def pending(group):
    from escalation.prefix import restore

    item, err = restore(group)
    original = json.loads((ROOT / "experiments/escalation/records/pending.json").read_text())
    dest = ROOT / "site/data/pending.js"
    if group == "prior":
        previous = json.loads(dest.read_text().strip().split("=", 1)[1].rstrip(";"))
        if "transfer" in previous:
            original["transfer"] = previous["transfer"]
    original[group] = item
    dest.write_text("globalThis.QData.pending=" + json.dumps(original, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("group", choices=("transfer", "prior"))
    a.add_argument("--pending", action="store_true")
    x = a.parse_args()
    build(x.group)
    if x.pending:
        pending(x.group)
