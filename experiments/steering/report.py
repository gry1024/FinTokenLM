"""Independent NumPy-only reproduction of the primary family from hourly sums and the 10-byte frames."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results"
ROLES = {
    "modern": (
        ("modern", "sender"),
        ("client", "cross"),
        ("cohort", "cross"),
        ("client", "local"),
        ("cohort", "local"),
    ),
    "early": (("early", "sender"), ("early", "cross"), ("early", "local")),
}
MAIN = {("modern", "sender"), ("cohort", "cross"), ("early", "sender"), ("early", "cross")}


def load(file):
    with file.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(file, rows):
    with file.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def draws(t, n, loss):
    ix = ((t - t[0]) // 3600).astype(int)
    if not np.array_equal(ix * 3600 + t[0], t) or np.any(np.diff(ix) <= 0):
        raise ValueError("clock")
    x = np.zeros((1 + ix[-1], loss.shape[1] + 1))
    x[ix] = np.column_stack([n, loss])
    b = 168
    full, tail = divmod(len(x), b)
    starts = np.random.default_rng(22185).integers(
        len(x), size=(6000, full + int(tail > 0)), dtype=np.int32
    )
    cs = np.vstack([np.zeros(x.shape[1]), np.cumsum(np.vstack([x, x[:b]]), axis=0)])
    j = starts[:, :full]
    z = (cs[j + b] - cs[j]).sum(1)
    if tail:
        j = starts[:, -1]
        z += cs[j + tail] - cs[j]
    return z[:, 1:] / z[:, :1]


def verify(source, rows):
    scores = []
    for file in sorted((source / "wire").glob("*.npz")):
        with np.load(file) as a:
            bits = np.unpackbits(a["frames"], axis=1).reshape(-1, 16, 5)
            code = bits @ np.array([16, 8, 4, 2, 1], dtype="u1")
            local = a["local_J32"][a["R"], code]
            scores.extend(np.square(a["actual"] - local).sum(1))
    np.testing.assert_allclose(rows, scores, atol=1e-11, rtol=0)


def aggregate(group, role, folder, summary):
    name = "sender" if role == "sender" else group + "_" + role
    with np.load(folder / (name + ".npz")) as z:
        keys = list(z["key"])
        t, n = z["t"], z["n"]
        loss = z["loss"]
        markets = z["byasset"]
        if role == "sender":
            verify(folder, loss[:, keys.index("J32")])
    stats = {}
    for row in summary:
        if row["group"] != group or row["reader"] != role:
            continue
        u = stats.setdefault(row["key"], {})
        for k in (
            "n",
            "events",
            "estimate",
            "brier_sum",
            "nll_sum",
            "tp10",
            "fp10",
            "tp20",
            "fp20",
        ):
            u[k] = u.get(k, 0.0) + float(row[k])
    bp = stats["none"]["brier_sum"]
    ref = "D5" if role == "cross" else "W"
    refdiff = bp - stats[ref]["brier_sum"]
    out = []
    for key, x in stats.items():
        if x["n"] != n.sum():
            raise ValueError("sample")
        out.append(
            dict(
                group=group,
                reader=role,
                key=key,
                n=int(x["n"]),
                events=int(x["events"]),
                brier=x["brier_sum"] / x["n"],
                gain=100 * (1 - x["brier_sum"] / bp),
                retained=100 * (bp - x["brier_sum"]) / refdiff if refdiff > 0 else "",
                nll=x["nll_sum"] / x["n"],
                expected=x["estimate"],
                tp10=int(x["tp10"]),
                fp10=int(x["fp10"]),
                tp20=int(x["tp20"]),
                fp20=int(x["fp20"]),
            )
        )
    exact = dict(zip(keys, loss.sum(0) / n.sum()))
    for k in keys:
        np.testing.assert_allclose(exact[k], stats[k]["brier_sum"] / n.sum(), atol=1e-12, rtol=0)
    sampled = dict(zip(keys, draws(t, n, loss).T))
    target = 0.2 * exact["none"] + 0.8 * exact[ref] - exact["J32"]
    b = 0.2 * sampled["none"] + 0.8 * sampled[ref] - sampled["J32"]
    p = (1 + int(np.sum((b - target) >= target))) / 6001
    lo, hi = np.quantile(b, [0.025, 0.975])
    j32 = next(row for row in out if row["key"] == "J32")
    central = dict(
        group=group,
        reader=role,
        n=j32["n"],
        primary=int((group, role) in MAIN),
        reference=ref,
        base=exact["none"],
        ref=exact[ref],
        model=exact["J32"],
        gain=j32["gain"],
        retained=j32["retained"],
        margin=target,
        low=lo,
        high=hi,
        p=p,
        holm="",
        passes="",
    )
    pairs = []
    for k in ("J32", "W", "D5", "Grid", "Z"):
        for control in keys if k == "J32" else ("none",):
            if k == control:
                continue
            delta = exact[control] - exact[k]
            diff = sampled[control] - sampled[k]
            diffp = (1 + int((np.abs(diff - delta) >= abs(delta)).sum())) / 6001
            low, high = np.quantile(100 * diff / sampled[control], [0.025, 0.975])
            wins = markets[:, keys.index(control)] - markets[:, keys.index(k)]
            pairs.append(
                dict(
                    group=group,
                    reader=role,
                    key=k,
                    reference=control,
                    gain=100 * delta / exact[control],
                    low=low,
                    high=high,
                    p=diffp,
                    months=int((wins.sum(1) > 0).sum()),
                    assets=int((wins.sum(0) > 0).sum()),
                )
            )
    return out, central, pairs


def main():
    total = []
    cases = []
    direction = []
    tests = []
    auxiliary = []
    for family, streams in ROLES.items():
        folder = ROOT / family
        summary = load(folder / "months.csv")
        examples = json.loads((folder / "cases.json").read_text())
        for group, role in streams:
            rows, test, pairs = aggregate(group, role, folder, summary)
            total.extend(rows)
            tests.append(test)
            auxiliary.extend(pairs)
            if role == "cross":
                selected = [r for r in examples if r["group"] == group]
                for outcome in (True, False):
                    first = next(
                        (
                            r
                            for r in selected
                            if r["local"]["event"] == r["remote"]["event"] == outcome
                        ),
                        None,
                    )
                    if first:
                        cases.append(first)
        d = load(folder / "direction.csv")
        for key in dict.fromkeys(r["key"] for r in d):
            relevant = [r for r in d if r["key"] == key]

            def summed(tag):
                return sum(float(r[tag]) for r in relevant)

            direction.append(
                dict(
                    calendar=family,
                    key=key,
                    min_used=min(int(r["used"]) for r in relevant),
                    individual_r2=1 - summed("sse") / summed("sst"),
                    mean_r2=1 - summed("across_sse") / summed("across_sst"),
                )
            )
    primary = sorted((x for x in tests if x["primary"]), key=lambda r: r["p"])
    if len(primary) != 4:
        raise ValueError("incorrect family size")
    floor = 0.0
    for i, v in enumerate(primary):
        floor = max(floor, min(1.0, v["p"] * (4 - i)))
        v["holm"] = floor
        v["passes"] = int(v["margin"] > 0 and v["ref"] < v["base"] and floor < 0.05)
    save(ROOT / "scores.csv", total)
    save(ROOT / "margin.csv", tests)
    save(ROOT / "comparisons.csv", auxiliary)
    save(ROOT / "direction.csv", direction)
    (ROOT / "examples.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    )
    for k in tests:
        print(
            k["group"],
            k["reader"],
            k["reference"],
            *[round(k[x], 4) for x in ("gain", "retained", "p")],
            k["holm"],
            k["passes"],
        )


if __name__ == "__main__":
    main()
