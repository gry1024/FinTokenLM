"""Receiver choice under a pre-specified future query mix. No model training."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
LQ = HERE.parent
MEANING = LQ.parent
sys.path.insert(0, str(MEANING.parent))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(MEANING.parent) / _sub)) if (Path(MEANING.parent) / _sub).is_dir() else None
import numpy as np
from meaning.latequery.questions import ARMS, REVISIONS, events, issue, original, reader
from meaning.revision.read import tables as annual
from meaning.ties.score import apply
from proof.read import Calendar

GROUPS = ("late", "first", "blind")
TASKS = ("RV", "N")
FIELDS = [48, 55]
MIXES = (0.0, 0.25, 0.50, 0.75, 1.0)


def inputs(group):
    names, t, ix, ids = original(group)
    codes = {k: ids[:, j] for j, k in enumerate(ARMS)}
    if group == "blind":
        with np.load(MEANING / "data/december.npz") as f:
            y = apply(
                "blind",
                f["t"],
                f["asset"],
                np.unpackbits(f["labels"], axis=1, count=66),
                "also_double",
            )[:, FIELDS]
    else:
        with np.load(REVISIONS / (group + ".npz")) as f:
            y = np.unpackbits(f["labels"], axis=1, count=66)[:, FIELDS]
            codes["V"] = f["codes"][:, f["arms"].tolist().index("V")]
    return names, t, ix, codes, y


def released():
    out = {}
    for k in ARMS:
        root = MEANING if k == "W" else MEANING / "wire"
        out[k] = np.fromfile(root / (k + ".u16"), "<u2").reshape(32, 66).astype("d") / 10000
    return out


def evaluate(g):
    names, t, ix, codes, old = inputs(g)
    with np.load(LQ / (g + ".npz")) as f:
        stats = f["stats"].astype("d")
        stats[f["edits"]] = f["exact"]
        y = events(stats)
        months = f["periods"]
        n = f["n"]
        yes = f["yes"]
        np.testing.assert_array_equal(t, f["t"])
        np.testing.assert_array_equal(ix, f["asset"])
    with np.load(LQ / ("direct_" + g + ".npz")) as f:
        di = f["codes"]
        dn = f["n"]
        dy = f["yes"]
        np.testing.assert_array_equal(months, f["periods"])
    arms = list(ARMS) + ["direct", "calibrated"]
    with np.load(HERE / (g + ".npz")) as f:
        cal = f["cal"]
        v_yes = f["v_yes"]
        v_count = f["v_count"]
        np.testing.assert_array_equal(months, f["periods"])
        np.testing.assert_array_equal(dn, f["direct_n"])
    if g != "blind":
        arms.append("V")
    # Each row is one market-hour. Columns 0 and 1 are errors if the
    # recipient asks the initial question, or a uniform new question.
    row = {task: {k: np.empty((len(y), 2)) for k in arms} for task in TASKS}
    forecasts = {k: np.empty(old.shape) for k in arms}
    dates = t.astype("datetime64[s]").astype("datetime64[M]")
    np.testing.assert_array_equal(np.unique(dates).astype("U"), months)
    for i, m in enumerate(months):
        on = dates == np.datetime64(m)
        main = released() if g == "blind" else annual(m)
        supplementary = issue(n[i], yes[i])
        if "V" in arms:
            supplementary["V"] = reader(v_count[i], v_yes[i])
        for k, tab in supplementary.items():
            a = codes[k][on]
            err = ((tab[a].astype("d") / 10000 - y[on]) ** 2).mean(1)
            forecasts[k][on] = main[k][a][:, FIELDS]
            ordinary = (forecasts[k][on] - old[on]) ** 2
            for j, task in enumerate(TASKS):
                row[task][k][on, 0] = ordinary[:, j]
                row[task][k][on, 1] = err
        for j, task in enumerate(TASKS):
            a = di[on, j]
            q = reader(dn[i, j], dy[i, j])[a].astype("d") / 10000
            err = ((q - y[on]) ** 2).mean(1)
            forecasts["direct"][on, j] = a.astype("d") / 31
            row[task]["direct"][on, 0] = (forecasts["direct"][on, j] - old[on, j]) ** 2
            row[task]["direct"][on, 1] = err
            q = reader(dn[i, j], cal[i, j, :, None])[a, 0].astype("d") / 10000
            forecasts["calibrated"][on, j] = q
            row[task]["calibrated"][on, 0] = (q - old[on, j]) ** 2
            row[task]["calibrated"][on, 1] = err
    meta = dict(hours=len(np.unique(t)), assets=names)
    clock = Calendar(meta, dict(t=t, asset=ix, previous=np.zeros(len(t))), 168)
    # Descriptive identity, not another forecasting model. Never use test
    # frequencies to change an answer or decide which packet to send.
    bias = []
    for j, task in enumerate(TASKS):
        for arm, prob in forecasts.items():
            err = prob[:, j] - old[:, j]
            bias.append(
                dict(
                    group=g,
                    task=task,
                    arm=arm,
                    n=len(err),
                    actual=old[:, j].mean(),
                    reported=prob[:, j].mean(),
                    bias_squared=err.mean() ** 2,
                    centered_error=err.var(),
                    brier=np.mean(err**2),
                )
            )
    return row, clock, bias


def crossing(line, ref):
    """The line lies below ref where their linearly mixed losses satisfy ref - line > 0."""
    d = np.asarray(ref) - line
    if d[0] == d[1]:
        return ("equal" if not d[0] else "always" if d[0] > 0 else "never"), None
    r = d[0] / (d[0] - d[1])
    if 0 <= r <= 1:
        return ("above" if d[1] > d[0] else "below"), float(r)
    return ("always" if d[0] > 0 else "never"), None


def lower_envelope(lines):
    """Descriptive intervals only. Grouping by the winner on test data is not a policy."""
    points = {0.0, 1.0}
    for k, a in lines.items():
        for j, b in lines.items():
            if j <= k:
                continue
            _, r = crossing(a, b)
            if r is not None:
                points.add(r)
    start = sorted(points)
    pieces = []
    for lo, hi in zip(start, start[1:]):
        mid = (lo + hi) / 2
        best = min(lines, key=lambda k: lines[k][0] * (1 - mid) + lines[k][1] * mid)
        if pieces and pieces[-1]["arm"] == best:
            pieces[-1]["stop"] = hi
        else:
            pieces.append(dict(start=lo, stop=hi, arm=best))
    return pieces


def report(g, task, rows, clock, lines):
    rows_out = []
    limits = []
    for ref, arr in rows.items():
        if ref == "W":
            continue
        comparison, point = crossing(lines["W"], lines[ref])
        limits.append(dict(group=g, task=task, ref=ref, W_better_when=comparison, r=point))
        for r in MIXES:
            w = np.array([1 - r, r])
            a = clock.paired(rows["W"] @ w, arr @ w)
            low, high = a["blocks"]["168"]["absolute"]
            rows_out.append(
                dict(
                    group=g,
                    task=task,
                    ref=ref,
                    r=r,
                    n=a["n"],
                    W=a["model"],
                    other=a["reference"],
                    delta=a["absolute"],
                    low=low,
                    high=high,
                    markets=a["assets"],
                    wins=a["wins"],
                )
            )
    return limits, rows_out


def write_csv(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    lines = {}
    limits = []
    paired = []
    envelope = {}
    bias = []
    for g in GROUPS:
        data, clock, summary = evaluate(g)
        bias.extend(summary)
        lines[g] = {}
        envelope[g] = {}
        for task, rows in data.items():
            coords = {k: v.mean(0).tolist() for k, v in rows.items()}
            lines[g][task] = coords
            envelope[g][task] = lower_envelope(coords)
            print(g, task, envelope[g][task], flush=True)
            u, v = report(g, task, rows, clock, coords)
            limits.extend(u)
            paired.extend(v)
    (HERE / "lines.json").write_text(json.dumps(lines, indent=1, allow_nan=False) + "\n")
    (HERE / "envelope.json").write_text(json.dumps(envelope, indent=1, allow_nan=False) + "\n")
    write_csv("crossings.csv", limits)
    write_csv("paired.csv", paired)
    write_csv("bias.csv", bias)


if __name__ == "__main__":
    run()
