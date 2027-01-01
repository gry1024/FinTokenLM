"""Exploratory only. Calibrate X and T separately, without retroactively calling skipped T."""

from __future__ import annotations

import argparse
import json
import sys

sys.dont_write_bytecode = True
from decisions import HERE, THRESHOLD, difference, policy
import numpy as np
from proof.read import Calendar, load
from calibration.online import replay


def gate(group):
    meta, z = load(group)
    n = meta["n"]
    pending = HERE.parents[2] / "site/data/pending.js"
    extension = (
        json.loads(pending.read_text(encoding="utf8").strip().split("=", 1)[1].rstrip(";"))
        if pending.is_file()
        else {}
    )
    known = group in extension
    extra = extension.get(group, [])

    def column(k):
        return np.r_[z[k].astype(float), [r[k] for r in extra]]

    time = column("t").astype("i8")
    asset = column("asset").astype("i8")
    t, row = np.unique(time, return_inverse=True)
    nmarket = len(meta["assets"])
    assert len(np.unique(row * nmarket + asset)) == len(asset)
    y = z["y"] > 1
    labels = np.r_[y.astype(float), np.full(len(extra), np.nan)]

    def calibrate(p, asked):
        issued = np.full((len(t), nmarket), np.nan)
        result = np.full_like(issued, np.nan)
        # No probability and no outcome for a second opinion we did not request.
        positions = (row[asked], asset[asked])
        issued[positions] = p[asked]
        result[positions] = labels[asked]
        return replay(t, issued, result)[1][row, asset]

    all_rows = np.ones(len(time), bool)
    x = calibrate(column("p__raw"), all_rows)
    ask = (x >= 0.10) & (x < 4 / 15)
    raw_t = column("p__word")
    used = calibrate(raw_t, ask)
    selective = x.copy()
    selective[ask] = 0.75 * x[ask] + 0.25 * used[ask]

    # A different deployment policy gets its own historical calibration bank.
    full = 0.75 * x + 0.25 * calibrate(raw_t, all_rows)
    clock = Calendar(meta, z, 168)
    reports = {}
    for label, p, called in (("all", full, all_rows), ("selected", selective, ask)):
        result = difference(clock, y, p[:n], x[:n])
        reports[label] = dict(
            calls=int(called.sum()),
            batches=int(len(np.unique(time[called]))),
            decisions=policy(p[:n], y),
            versus_x=result,
        )
    a, b, c = (p[:n] >= THRESHOLD for p in (x, full, selective))
    return dict(
        group=group,
        complete_pending=known,
        origins=len(time),
        settled=n,
        pending_calls=int(ask[n:].sum()),
        x=policy(x[:n], y),
        readers=reports,
        full_changes=int((a != b).sum()),
        kept=int(((a != b) & (b == c)).sum()),
        lost_skipped=int(((a != b) & (a == c) & ~ask[:n]).sum()),
        lost_recalibrated=int(((a != b) & (a == c) & ask[:n]).sum()),
        new_changes=int(((a == b) & (a != c)).sum()),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group", choices=["transfer", "prior"])
    args = ap.parse_args()
    out = gate(args.group)
    doc = json.dumps(out, indent=1, allow_nan=False)
    (HERE / f"selective-{args.group}.json").write_text(doc + "\n", encoding="utf-8")
    print(doc)
