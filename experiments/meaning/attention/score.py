"""Compare equal review budgets from the shipped word IDs. NumPy only. No downloads."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
# Cap BLAS threads before importing NumPy.
from meaning.attention.common import (
    FIELDS,
    GROUPS,
    HERE,
    LQ,
    TESTS,
    base,
    months,
    slots,
)

import numpy as np
from meaning.latequery.questions import ARMS, reader
from meaning.latequery.reuse.score import released
from meaning.revision.read import tables
from proof.read import Calendar

METHODS = ("W", "C", "H", "S", "direct", "calibrated", "teacher", "quiet", "random")


def iso(t):
    return datetime.fromtimestamp(int(t), timezone.utc).isoformat().replace("+00:00", "Z")


def load(group):
    names, t, asset, word, direct, y = base(group)
    with np.load(HERE / (group + ".npz")) as f:
        extra = f["extra"]
        rank = f["rank"]
        flags = f["flags"]
        thin = np.unpackbits(f["thin"], count=len(rank)).astype(bool)
        jump = f["jump"]
        periods = f["periods"]
        sample = f["sample"]
    with np.load(LQ / "reuse" / (group + ".npz")) as f:
        np.testing.assert_array_equal(f["periods"], periods)
        totals = np.concatenate([f["direct_n"], jump[:, 0:1]], axis=1)
        yes = np.concatenate([f["cal"], jump[:, 1:2]], axis=1)
    assert (totals.sum(2) == totals[:, 0:1].sum(2)).all()
    t = np.r_[t, extra[:, 0]]
    asset = np.r_[asset, extra[:, 1]]
    word = np.vstack([word, extra[:, 2:6]])
    direct = np.vstack([direct, np.rint(extra[:, 6:8] * 31 / 10000).astype("u1")])
    direct = np.column_stack((direct, flags & 31))
    # Add the issue-time rows even when outcomes remain entirely unknown.
    dates = months(t)
    stamps, hour = np.unique(t, return_inverse=True)
    pos = hour, asset
    shape = len(stamps), len(names)
    valid = np.zeros(shape, bool)
    valid[pos] = True
    assert valid.sum() == len(t) and valid.sum(1).min() >= 2

    def dense(values):
        out = np.zeros((*shape, *values.shape[1:]), values.dtype)
        out[pos] = values
        return out

    scores = {k: np.zeros((len(t), 3), dtype="i4") for k in (*ARMS, "calibrated")}
    for i, m in enumerate(periods):
        use = dates == m
        main = released() if group == "blind" else tables(m)
        for k, arm in enumerate(ARMS):
            scores[arm][use] = np.rint(10000 * main[arm][word[use, k]][:, FIELDS])
        for k in range(3):
            calibrated = reader(totals[i, k], yes[i, k, :, None])[:, 0]
            scores["calibrated"][use, k] = calibrated[direct[use, k]]
    scores["direct"] = direct.astype("i4")
    scores["teacher"] = np.column_stack([(rank >> k) & 15 for k in (4, 8, 12)]).astype("i4")
    pace = (rank & 15).astype("i4")
    scores["quiet"] = np.repeat((-pace)[:, None], 3, axis=1)
    scores["random"] = np.zeros_like(scores["quiet"])
    labels = np.zeros((len(t), 3), bool)
    labels[: len(y)] = y
    big = (flags[:, None] & (1 << np.arange(5, 8))) > 0
    return dict(
        names=names,
        stamps=stamps,
        valid=valid,
        unknown=dense(np.arange(len(t)) >= len(y)),
        result=dense(labels),
        scale=dense(big),
        thin=dense(thin),
        pace=dense(pace),
        word=dense(word),
        scores={k: dense(scores[k]) for k in METHODS},
        sample=sample,
    )


def game(cards, task, universe):
    # Preserve the placement of ties and the two available seats.
    return {k: slots(v[:, :, task], universe) for k, v in cards.items()}


def one_replay(d):
    """First pre-specified December observation. No selection on forecast or outcome."""
    names = d["names"]
    header = dict(t=int(d["stamps"][0]), utc=iso(d["stamps"][0]), assets=names)
    words = d["word"][0]
    header["W_packet"] = (
        int(sum(int(a) << (75 - 5 * i) for i, a in enumerate(words[:, 0])))
        .to_bytes(10, "big")
        .hex()
    )
    (HERE / "example.w16").write_bytes(bytes.fromhex(header["W_packet"]))
    details = []
    points = d["sample"]
    for i, name in enumerate(names):
        v = points[i]
        details.append(
            dict(
                asset=name,
                words=dict(zip(ARMS, words[i].tolist())),
                count_before=int(v[0]),
                future_rv_bp=float(v[1]),
                future_count=int(v[2]),
                future_peak_bp=float(v[3]),
                ratios=v[4:7].tolist(),
                teacher_1e4=v[7:10].astype(int).tolist(),
            )
        )
    header["records"] = details
    header["tasks"] = {}
    scores = {k: v[:1] for k, v in d["scores"].items()}
    for j, task in enumerate(TESTS):
        selected = game(scores, j, d["valid"][:1])
        header["tasks"][task] = dict(
            outcomes=d["result"][0, :, j].astype(int).tolist(),
            probabilities_1e4={k: scores[k][0, :, j].tolist() for k in (*ARMS, "calibrated")},
            direct_31=scores["direct"][0, :, j].tolist(),
            seats={k: v[0].tolist() for k, v in selected.items()},
        )
    (HERE / "example.json").write_text(
        json.dumps(header, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    )


def get_clock(stamps):
    # Calendar fills the deliberate month-end gaps with empty hours. Only
    # non-empty hours contribute to the bootstrap denominator.
    ids = np.zeros(len(stamps), int)
    meta = dict(hours=len(stamps), assets=["all"])
    c = Calendar(meta, dict(t=stamps, asset=ids, previous=ids), 168)
    checks = 2 * c.resample(np.ones(len(stamps)))

    def interval(signed, minimum, maximum):
        lower = c.resample(signed + minimum) * 100 / checks
        upper = (
            lower
            if not minimum.any() and not maximum.any()
            else c.resample(signed + maximum) * 100 / checks
        )
        return float(np.quantile(lower, 0.025)), float(np.quantile(upper, 0.975))

    return interval


def score_one(plan, labels, missing, thin, interval):
    """Exact point identification or sharp bounds using the same missing outcome."""
    rows = {}
    w = plan["W"]
    denominator = 2 * len(w)
    for method, b in plan.items():
        assert np.allclose(b.sum(1), 2)
        hits = (b * labels).sum()
        unknown = (b * missing).sum()
        net = w - b
        signed = (net * labels).sum(1)
        minimum = (np.minimum(0, net) * missing).sum(1)
        maximum = (np.maximum(0, net) * missing).sum(1)
        lower, upper = interval(signed, minimum, maximum)
        gain = signed.sum()
        incoming = np.maximum(0, net)
        outgoing = np.maximum(0, -net)
        rows[method] = dict(
            hits_min=hits,
            hits_max=hits + unknown,
            rate_min=100 * hits / denominator,
            rate_max=100 * (hits + unknown) / denominator,
            diff_min=100 * (gain + minimum.sum()) / denominator,
            diff_max=100 * (gain + maximum.sum()) / denominator,
            low=lower,
            high=upper,
            thin_checks=(b * thin).sum(),
            boundary_tie_hours=((b > 0) & (b < 1)).any(1).sum(),
            reassigned=incoming.sum(),
            extra_known_hits=(incoming * labels).sum(),
            lost_known_hits=(outgoing * labels).sum(),
            extra_unresolved=(incoming * missing).sum(),
            lost_unresolved=(outgoing * missing).sum(),
        )
    return rows


def paired(a, b):
    return [round(float(a), 6), round(float(b), 6)]


def pair(row, name):
    return paired(row[name + "_min"], row[name + "_max"])


def summarize(g, d, all_rows):
    valid = d["valid"]
    unknown = d["unknown"]
    counts = valid.sum(1)
    # Receiving the active list is extra side information, identical for all arms.
    top = (counts + 1) // 2
    cut = np.sort(np.where(valid, d["pace"], -1), axis=1)[np.arange(len(top)), -top]
    active = valid & (d["pace"] >= cut[:, None])
    ts = d["stamps"]
    H = len(ts)
    interval = get_clock(ts)
    summary = dict(
        hours=H,
        checks=2 * H,
        candidates=int(valid.sum()),
        markets=[int(counts.min()), int(counts.max())],
        unknown=int(unknown.sum()),
        start=iso(ts[0]),
        end=iso(ts[-1]),
        thin=int(d["thin"].sum()),
        tasks={},
    )
    for j, task in enumerate(TESTS):
        y = d["result"][:, :, j]
        full = game(d["scores"], j, valid)
        active_plan = game(d["scores"], j, active)
        conditions = {
            "all": (full, valid),
            "active": (active_plan, active),
            "material": (full, d["scale"][:, :, j] | unknown),
            "thin": (full, d["thin"]),
            "other": (full, valid & ~d["thin"]),
        }
        out = {}
        for scope, (plan, mask) in conditions.items():
            labels = y & mask
            missing = unknown & mask
            scores = score_one(plan, labels, missing, d["thin"], interval)
            out[scope] = scores
            for k, row in scores.items():
                all_rows.append(
                    dict(
                        group=g,
                        task=task,
                        scope=scope,
                        method=k,
                        hours=H,
                        checks=2 * H,
                        events_min=labels.sum(),
                        events_max=labels.sum() + missing.sum(),
                        **row,
                    )
                )
        arms = {}
        for k, r in out["all"].items():
            arms[k] = dict(
                hits=pair(r, "hits"),
                rate=pair(r, "rate"),
                delta=pair(r, "diff"),
                ci=paired(r["low"], r["high"]),
                ties=int(r["boundary_tie_hours"]),
                thin_check_pct=round(100 * float(r["thin_checks"]) / (2 * H), 5),
                thin=pair(out["thin"][k], "rate"),
                active=pair(out["active"][k], "rate"),
                material=pair(out["material"][k], "rate"),
            )
        summary["tasks"][task] = dict(
            events=[int(y.sum()), int(y.sum() + unknown.sum())], arms=arms
        )
    return summary


def report():
    out = {}
    rows = []
    missing_rows = []
    for g in GROUPS:
        d = load(g)
        out[g] = summarize(g, d, rows)
        for h, i in zip(*np.where(d["unknown"])):
            missing_rows.append(
                dict(
                    group=g,
                    utc=iso(d["stamps"][h]),
                    asset=d["names"][i],
                    **dict(zip(ARMS, d["word"][h, i].tolist())),
                )
            )
        if g == "first":
            initial = d["valid"].sum(1) == 15
            subset = {
                k: v if k in ("names", "sample") else v[initial]
                for k, v in d.items()
                if k != "scores"
            }
            subset["scores"] = {k: v[initial] for k, v in d["scores"].items()}
            out["first15"] = summarize("first15", subset, rows)
        if g == "blind":
            one_replay(d)
    for fname, data in (("actions.csv", rows), ("unresolved.csv", missing_rows)):
        with (HERE / fname).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            for r in data:
                writer.writerow(
                    {
                        k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                        for k, v in r.items()
                    }
                )
    (HERE / "summary.json").write_text(
        json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n"
    )
    for g, row in out.items():
        print(g, row["hours"], row["unknown"])
        for task, v in row["tasks"].items():
            print(task, [(k, round(r["rate"][0], 2), r["ci"]) for k, r in v["arms"].items()])


if __name__ == "__main__":
    report()
