"""Paired testing of a July sender kept offline for four new months. NumPy only."""

from __future__ import annotations
import argparse, csv, sys, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from proof.read import Calendar, holm
from meaning.read import losses, FAMILIES, STARTS
from meaning.revision.read import tables, solve

PRIMARY = (
    ("W", "C", "60"),
    ("W", "C", "no_jump"),
    ("W", "D", "60"),
    ("V", "W", "60"),
    ("U", "V", "60"),
    ("U", "P", "60"),
    ("U", "Q", "60"),
)
OTHER = (
    ("W", "S"),
    ("W", "H"),
    ("W", "mean"),
    ("W", "Q"),
    ("V", "C"),
    ("U", "C"),
    ("U", "W"),
    ("U", "teacher"),
    ("V", "teacher"),
    ("W", "teacher"),
)
WIDTHS = ["U" + str(b) if b != 5 else "U" for b in range(1, 9)]
GRID = (2, 3, 4, 5, 8)


def load(folder=HERE):
    with np.load(folder / "hours.npz") as f:
        z = dict(f)
    z["previous"] = np.full(len(z["t"]), np.nan)
    return z


def dictionary():
    tab = tables("2026-07")
    with np.load(HERE / "counts.npz") as f:
        for v in f.files:
            if v.endswith("_n"):
                tab[v[:-2]] = solve(f[v], f[v[:-2] + "_cross"])
    return tab


def direct():
    with np.load(HERE / "per_question.npz") as f:
        sets = {}
        for b in (*GRID, 0):
            n, p = f["n" + str(b)], f["z" + str(b)]
            sets[b] = np.column_stack([solve(n[:, j], p[:, j, None])[:, 0] for j in range(22)])
        return sets, f["threshold"]


def calls(z, tab):
    for k, v in zip(z["arms"], z["codes"].T):
        yield str(k), tab[k][v], True
    yield "mean", np.broadcast_to(tab["mean"], (len(z["t"]), 66)), True
    p = z["teacher"].astype("d")
    yield "teacher", p, False
    maps, cut = direct()
    for b in GRID:
        raw = 2**b - 1
        packed = np.rint(p * raw).astype(int)
        yield "raw" + str(b), packed / raw, False
        yield "fit" + str(b), maps[b][packed, np.arange(p.shape[1])], False
    v = np.column_stack([np.searchsorted(c, r, side="right") for c, r in zip(cut.T, p.T)])
    yield "quantile", maps[0][v, np.arange(p.shape[1])], False


def compare(z):
    names = z["assets"].tolist()
    n = len(z["t"])
    dates = z["t"].astype("datetime64[s]").astype("datetime64[M]")
    m = np.unique(dates)
    meta = dict(assets=names, n=n, hours=len(np.unique(z["t"])), months=m.astype(str).tolist())
    cal = Calendar(meta, z, 168)
    y = np.unpackbits(z["labels"], count=66, axis=1)
    tab = dictionary()
    parts, means = {}, {}
    for k, p, all_steps in calls(z, tab):
        d = (p[:, -22:] - y[:, -22:]) ** 2
        g = np.column_stack([d[:, s:e].mean(1) for s, e in zip(STARTS, STARTS[1:])])
        scores = {"60": g.mean(1), "no_jump": g[:, :4].mean(1), "single": d[:, 4].copy()}
        if all_steps:
            end = losses(p, y).mean(2)
            scores["5"] = end[:, 0]
            scores["15"] = end[:, 1]
        for f, x in zip(FAMILIES, g.T):
            scores[f] = x
        parts[k] = scores
        means[k] = {s: float(v.mean()) for s, v in scores.items()}
        means[k].update(
            by_event=d.mean(0).tolist(), monthly=[float(scores["60"][dates == t].mean()) for t in m]
        )
    tests = {}
    for a, b, t in PRIMARY:
        tests[a + "/" + b + ":" + t] = cal.paired(parts[a][t], parts[b][t])
    adjusted = holm([v["blocks"]["168"]["p"] for v in tests.values()])
    for r, p in zip(tests.values(), adjusted):
        r.update(holm=p, passed=p < 0.05 and r["blocks"]["168"]["percent"][0] > 0)
    checks = []
    pairs = list(
        dict.fromkeys(
            [q[:2] for q in PRIMARY]
            + list(OTHER)
            + [(k, "U") for k in WIDTHS if k != "U"]
            + [("U", "fit" + str(b)) for b in GRID]
            + [("U", "quantile")]
        )
    )
    for i, (a, b) in enumerate(pairs):
        for tag in parts[a]:
            if tag not in parts[b] or i > 15 and tag != "60":
                continue
            key = a + "/" + b + ":" + tag
            v = tests.get(key) or cal.paired(parts[a][tag], parts[b][tag])
            h = v["blocks"]["168"]
            checks.append(
                dict(
                    pair=a + "/" + b,
                    question=tag,
                    candidate=v["model"],
                    control=v["reference"],
                    gain=v["percent"],
                    lo=h["percent"][0],
                    hi=h["percent"][1],
                    p=h["p"],
                    holm=v.get("holm", ""),
                    improved=v["wins"],
                    markets=v["assets"],
                )
            )
    part = []
    for name in names:
        sel = z["asset"] == names.index(name)
        if sel.any():
            part.append(
                dict(
                    asset=name,
                    n=int(sel.sum()),
                    **{k: float(row["60"][sel].mean()) for k, row in parts.items()},
                )
            )
    bits = []
    for k, x in enumerate(WIDTHS, 1):
        v = means[x]
        bits.append(
            dict(
                arm=x,
                bits=k,
                levels=1 << k,
                batch_16=2 * k,
                table=44 * (1 << k),
                score=v["60"],
                ratio=100
                * (means["mean"]["60"] - v["60"])
                / (means["mean"]["60"] - means["teacher"]["60"]),
            )
        )
    sums = dict(
        **meta,
        counts=np.bincount(z["asset"], minlength=len(names)).tolist(),
        positives=y[:, 44:].sum(0).tolist(),
        scores=means,
        primary=tests,
        width=bits,
        active=len(part),
        begin=int(z["t"].min()),
        end=int(z["t"].max()),
    )
    return sums, checks, part


def save_table(file, rows):
    with (HERE / file).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(save):
    summary, pairs, assets = compare(load())
    print(summary["n"], summary["active"], summary["hours"], summary["months"])
    for k, v in summary["primary"].items():
        print(
            k,
            round(v["percent"], 5),
            np.round(v["blocks"]["168"]["percent"], 4),
            round(v["holm"], 6),
            v["wins"],
            np.round(v["monthly"], 4),
            v["passed"],
        )
    for k, v in summary["scores"].items():
        print(k, *(format(v[s], ".7f") for s in ["60", "single"]), flush=True)
    if save:
        (HERE / "report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
        )
        save_table("pairs.csv", pairs)
        save_table("markets.csv", assets)
        save_table("bits.csv", summary["width"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    main(p.parse_args().save)
