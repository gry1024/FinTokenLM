"""Lightweight, static classroom records from the reproducible cache; no model dependencies."""

import argparse
import csv
import json
import os
from pathlib import Path

ROOT = Path(os.getenv("QL_DATA", Path.home() / ".cache/quantllm")) / "field" / "lab_refs_rate"
GROUPS = ("client", "cohort", "early")
AXES = ("risk", "speed", "mean")
MAIN = (
    "none",
    "S22",
    "P4",
    "P5",
    "F44",
    "S23",
    "S32",
    "S33",
    "S55",
    "H",
    "C",
    "W",
    "shape",
    "T",
    "F88",
)
PARITY = tuple(f"P{i}" for i in range(1, 9))
MIRROR = tuple(f"P{i}N" for i in (2, 4, 6, 8))


def read(name, group=""):
    with (ROOT / group / (name + ".csv")).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def number(v):
    if v in ("True", "False"):
        return v == "True"
    if v == "":
        return None
    try:
        return int(v)
    except ValueError:
        try:
            return round(float(v), 9)
        except ValueError:
            return v


def small(row, columns):
    return {k: number(row[k]) for k in columns.split()}


def save(dest, name, items):
    with (dest / (name + ".csv")).open("w", encoding="utf8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def split_by_budget():
    """Descriptive product-code envelope. The chosen split is fixed across both later panels."""
    d = read("scores", "client")
    return [
        min(
            (r for r in d if r["name"].startswith("S") and int(r["bits"]) == i),
            key=lambda r: (-float(r["mean"]), r["name"]),
        )["name"]
        for i in range(1, 9)
    ]


def timing(group, scores, selected):
    seconds = read("timing", group)
    for row in scores:
        if row["name"] not in selected:
            continue
        x = dict(
            group=group, **small(row, "name rows mapping_s calibration_s emit_s pack_s read_s")
        )
        for part in ("vocab", "cal", "evaluation"):
            x["shared_" + part + "_s"] = round(sum(float(t[part]) for t in seconds), 6)
        yield x


def export(dest):
    dest.mkdir(exist_ok=True, parents=True)
    split = split_by_budget()
    selected = set(MAIN + PARITY + MIRROR + tuple(split))
    browser = {
        "schema": 1,
        "panels": {},
        "split": split,
        "primary": ["P5", "S22", "P4", "F44"],
        "reference": "C",
        "retention": [0.8, 0.8, 0.9],
        "block_hours": 168,
        "draws": 6000,
        "units": {
            "risk": "%",
            "speed": "%",
            "mean": "%",
            "shared": "B",
            "wire": "B",
            "extra_per_100h": "events",
        },
    }
    coverage = read("coverage")
    all_rows = []
    months = []
    intervals = []
    timing_rows = []
    bin_rows = []
    for group in GROUPS:
        stats = [r for r in coverage if r["group"] == group]
        panel = {
            "months": [stats[0]["month"], stats[-1]["month"]],
            "clocks": sum(int(r["hours"]) for r in stats),
            "rows": sum(int(r["complete"]) for r in stats),
            "absent": sum(int(r["missing"]) for r in stats),
            "markets": [min(int(r["low"]) for r in stats), max(int(r["high"]) for r in stats)],
            "models": {},
        }
        bounds = {r["method"]: r for r in read("bounds", group) if r["block"] == "168"}
        scores = read("scores", group)
        timing_rows += list(timing(group, scores, selected))
        for line in scores:
            key = line["name"]
            z = bounds[key]
            row = dict(
                group=group,
                **small(
                    line,
                    "name bits rows origins risk speed mean risk_brier speed_brier risk_nll speed_nll risk_bias speed_bias risk_ece speed_ece risk_top3 speed_top3 wire encoder reader0 reader1 shared total raw network unicast active entropy",
                ),
            )
            row.update(
                small(
                    z,
                    "C_risk_margin C_speed_margin C_mean_margin C_risk_sim C_speed_sim C_mean_sim",
                )
            )
            all_rows.append(row)
            if key not in selected:
                continue
            detail = small(
                line,
                "bits risk speed mean risk_brier speed_brier risk_nll speed_nll risk_ece speed_ece risk_top3 speed_top3 wire shared encoder reader0 reader1 total",
            )
            detail["mean_ci"] = [number(z["mean_lo"]), number(z["mean_hi"])]
            detail["vs_C"] = [number(z["C_mean_" + k]) for k in ("diff", "lo", "hi")]
            detail["publication_per_month"] = round(
                (int(line["shared"]) - int(line["wire"])) / 12, 3
            )
            detail["shared_per_row"] = number(line["shared_per_row"])
            panel["models"][key] = detail
            intervals.append(
                dict(
                    group=group,
                    **small(
                        z,
                        "method risk_lo risk_hi speed_lo speed_hi mean_lo mean_hi C_mean_diff C_mean_lo C_mean_hi P5_mean_diff P5_mean_lo P5_mean_hi",
                    ),
                )
            )
        for line in read("monthly", group):
            if line["name"] in MAIN:
                months.append(
                    dict(
                        group=group,
                        **small(
                            line,
                            "period name rows origins risk speed mean risk_brier speed_brier wire shared total",
                        ),
                    )
                )
        for line in read("bins", group):
            if line["name"] in ("none", "C", "P5", "S22", "F44", "P4"):
                bin_rows.append(
                    dict(group=group, **small(line, "name axis bin n prob_sum events"))
                )
        panel["screen"] = {
            "point": sum(
                min(float(v["C_" + k + "_margin"]) for k in AXES) > 0
                for v in bounds.values()
                if v["C_risk_sim"] != ""
            ),
            "simultaneous": sum(
                min(float(v["C_" + k + "_sim"]) for k in AXES) > 0
                for v in bounds.values()
                if v["C_risk_sim"] != ""
            ),
        }
        browser["panels"][group] = panel
    for name, data in [
        ("widths", all_rows),
        ("intervals", intervals),
        ("months", months),
        ("times", timing_rows),
        ("bins", bin_rows),
    ]:
        save(dest, name, data)
    for name in (
        "decisions",
        "coverage",
        "omissions",
        "precision",
        "breakeven",
        "agreement",
        "reviews",
        "smooth",
        "tails",
        "link_differences",
        "clipping",
        "availability",
        "latency",
    ):
        save(dest, name, read(name))
    save(
        dest,
        "sparse",
        [r for r in read("sparse") if int(r["cal_rows"]) < 8 or int(r["raw_low_over_20"]) > 0],
    )
    save(dest, "decomposition", [r for r in read("decomposition") if r["name"] in selected])
    browser["comparisons"] = [
        small(r, "group method baseline risk speed mean holm pass")
        for r in read("decisions")
        if r["block"] == "168"
    ]
    browser["reviews"] = [
        small(r, "group comparison axis extra_per_100h lower upper")
        for r in read("reviews")
        if r["comparison"] in ("none", "S22", "C", "W")
    ]
    browser["smooth"] = [
        small(r, "group name penalty risk speed mean mean_diff_C mean_lo_C mean_hi_C")
        for r in read("smooth")
        if r["penalty"] == "16" and r["name"] in MAIN
    ]
    browser["maps"] = [
        small(r, "group name map_precision publication_month shared_per_row changed mean")
        for r in read("precision")
        if r["name"] in ("P5", "F44", "S22")
    ]
    browser["cliffs"] = [
        small(r, "group map_precision hours minimum_assets_P5_cheaper") for r in read("breakeven")
    ]
    (dest / "rate.json").write_text(
        json.dumps(browser, separators=(",", ":"), allow_nan=False), encoding="utf8"
    )
    (dest / "frame.json").write_text((ROOT / "frame.json").read_text(), encoding="utf8")
    (dest / "rule.json").write_text((ROOT / "rule.json").read_text(), encoding="utf8")
    print(dest, (dest / "rate.json").stat().st_size, "bytes for rate.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "snapshot")
    export(parser.parse_args().out)
