"""Decode the recorded 10-byte messages, grade both readers and score sequence controls.

The market set for the joint queue is all 32 instruments for which both sides
submitted on time. Each period is kept once. Five-minute refreshes are shown
without a claim of independent evidence or statistical equivalence.
"""

from __future__ import annotations
import argparse
import csv
import gzip
import io
from pathlib import Path
import sys
import json
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import ROOT
from study.record import Observation, Trial
from dispatch.coding import WIDTH

PAIR = ("live", "pair")
NAME = "project_parity_logistic"
TOP = (
    "none",
    NAME,
    "w_logistic",
    "project_local23_logistic",
    "project_local55_logistic",
    "project_continuous",
)
cols = ("risk", "speed")


def decode(packet):
    x = np.unpackbits(packet).reshape(-1, 5)
    code = x @ np.array([16, 8, 4, 2, 1], dtype="i4")
    return code, np.column_stack((code >> 2, 2 * (code & 3) + ((code >> 2) & 1)))


def rows(trial, table):
    source = trial.source
    for t in trial.valid:
        rec = trial.issued[t]
        packet = trial.data(t)
        code, idx = decode(packet["packet"])
        side = packet["side"]
        forecast = np.stack([table[j, side[:, j], idx[:, j]] for j in (0, 1)], axis=1)
        if not np.array_equal(forecast, packet["p__" + NAME]):
            raise ValueError("reader table disagrees with sealed forecast")
        if t in trial.ready:
            real = source.realized(t)
            obs = np.column_stack((real["y"], real["ratio"]))
            y = (obs > np.array([1.0, 1.75])).astype(float)
        else:
            obs = y = None
        other = {k: v for k, v in packet.items() if k.startswith(("brief__", "lang__"))}
        p = {k: packet["p__" + k] for k in WIDTH}
        yield dict(
            t=t,
            c=code,
            idx=idx,
            side=side,
            stamp=rec["issued_ms"],
            packet=packet["packet"].tobytes().hex(),
            p=p,
            obs=obs,
            y=y,
            other=other,
            assets=trial.assets,
            hash=rec["pred"],
        )


def itemize(group, row):
    x = row
    for i, name in enumerate(x["assets"]):
        rec = dict(
            group=group,
            t=x["t"],
            issued_ms=x["stamp"],
            packet_hex=x["packet"],
            asset=name,
            position=i,
            code=x["c"][i],
            r=x["side"][i, 0],
            n=x["side"][i, 1],
            risk_index=x["idx"][i, 0],
            speed_index=x["idx"][i, 1],
            risk_multiple=x["obs"][i, 0] if x["obs"] is not None else "",
            speed_multiple=x["obs"][i, 1] if x["obs"] is not None else "",
        )
        for name, values in x["p"].items():
            for j, column in enumerate(cols):
                rec[column + "__" + name] = values[i, j]
        for name, values in x["other"].items():
            rec[name] = values[i]
        rec["pred_sha256"] = x["hash"]
        yield rec


def top3(p, y):
    # Fractional credit for random tie-breaking within the final group.
    line = np.sort(p, axis=1)[:, -3:-2]
    over = p > line
    equal = p == line
    left = 3 - over.sum(1, keepdims=True)
    w = over + equal * left / equal.sum(1, keepdims=True)
    return (w * y).sum(1).mean(0)


def combine(series, whole):
    stamps = sorted(
        set.intersection(
            *(
                set(t for t, x in rows.items() if x["y"] is not None and (not whole or not t % 3600))
                for rows in series
            )
        )
    )
    if not stamps:
        return dict(stamps=[], n=0, scores={}, sequence={}, events=[0, 0])

    def get(fn):
        return np.stack([np.concatenate([fn(r[t]) for r in series]) for t in stamps])

    y = get(lambda x: x["y"])
    loss = lambda p: np.mean((p - y) ** 2, axis=(0, 1))
    base = loss(get(lambda x: x["p"]["none"]))
    results = {}
    for name in WIDTH:
        p = get(lambda x: x["p"][name])
        l = loss(p)
        g = 100 * (1 - l / base)
        results[name] = dict(
            brier=l.tolist(),
            gain=g.tolist(),
            mean=float(np.mean(g)),
            checked=top3(p, y).tolist(),
            expected=p.mean((0, 1)).tolist(),
        )
    seq = {}
    for name in series[0][stamps[0]]["other"]:
        p = get(lambda x: x["other"][name])
        seq[name] = float(np.mean((p - y[:, :, 0]) ** 2))
    return dict(
        stamps=stamps,
        n=int(y.size // 2),
        scores=results,
        sequence=seq,
        events=y.sum((0, 1)).astype(int).tolist(),
    )


def score(until, out=None, audit=True):
    records = {}
    stats = {}
    with np.load(ROOT / "src/models" / "dispatch.npz") as z:
        table = z["table__" + NAME]
    for key in PAIR:
        book = Trial(Observation(ROOT / key), "desk", until)
        info = book.summary()
        info["lag"] = list(info["lag"])
        if audit:
            info["receipts"] = book.reconcile(files=True)
        records[key] = {x["t"]: x for x in rows(book, table)}
        stats[key] = info
    for label, names in (("live", ["live"]), ("pair", ["pair"]), ("both", PAIR)):
        stats.setdefault(label, {})
        for kind in ("hour", "all"):
            stats[label][kind] = combine([records[v] for v in names], kind == "hour")
    if out:
        out = Path(out)
        out.mkdir(exist_ok=True, parents=True)
        (out / "desk.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
        )
        with (out / "desk.csv.gz").open("wb") as f:
            with gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as archive:
                with io.TextIOWrapper(archive, encoding="utf-8", newline="") as stream:
                    writer = None
                    for key, values in records.items():
                        for v in values.values():
                            for r in itemize(key, v):
                                if writer is None:
                                    writer = csv.DictWriter(stream, fieldnames=r)
                                    writer.writeheader()
                                writer.writerow(r)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--until", type=int, default=int(time.time()))
    p.add_argument("--audit", action="store_true", help="also check receipt and program hashes")
    args = p.parse_args()
    r = score(args.until, args.out, args.audit)
    for name, group in r.items():
        for f in ("hour", "all"):
            panel = group[f]
            print(name, f, len(panel["stamps"]), panel["n"], panel["events"])
            for k in TOP:
                x = panel["scores"].get(k)
                if x:
                    print(k, "Brier", np.round(x["brier"], 6), "average gain %", round(x["mean"], 3))
