"""Small, explicit table for the report. The raw JSON keeps all sensitivity runs."""

from __future__ import annotations

import argparse

from evaluate import METHODS, family, save
from panel_data import ARMS, PRIMARY


def delta(row):
    return {k: row[k] for k in ("pct", "ci", "wins", "monthWins", "holm") if k in row}


def summary(raw):
    info = raw["info"]
    model = {}
    a = raw["arms"]
    for name in ARMS:
        m = a["issued"]["models"][name]
        z = a["adjusted"]["models"][name]
        model[name] = dict(
            brier=m["brier"],
            after=z["brier"],
            risk=m["mean"],
            afterRisk=z["mean"],
            mcb=m["mcb"],
            dsc=m["dsc"],
            change=delta(raw["change"]["adjusted"][name]),
        )
    pairs = {}
    for x, b in PRIMARY:
        key = x + "/" + b
        row = {kind: delta(a[kind]["diffs"][key]) for kind in METHODS}
        row["corp"] = raw["attribution"][key]
        d = a["issued"]["detail"][key]
        e = a["adjusted"]["detail"][key]
        row["rank"] = d["rank"]
        row["partial"] = delta(d["high"])
        row["afterPartial"] = delta(e["high"])
        row["twcrps"] = delta(raw["severity"]["upperCRPS"][key])
        risk = []
        for r, s, level in zip(d["byK"][:5], e["byK"][:5], a["issued"]["models"][b]["anchor"]):
            risk.append(
                dict(
                    lo=level["lo"],
                    n=level["n"],
                    events=level.get("actual", 0),
                    before=delta(r),
                    after=delta(s),
                )
            )
        row["byK"] = risk
        for kind, detail in [("issued", d), ("adjusted", e)]:
            r = detail["byK"][-1]
            base = a[kind]["diffs"][key]
            weight = r["n"] / info["n"]
            row[kind]["upper"] = dict(
                n=r["n"],
                share=weight,
                lossShare=weight * r["base"] / base["base"],
                deltaShare=weight * r["delta"] / base["delta"]
                if abs(base["delta"]) > 1.0e-12
                else None,
                **delta(r),
            )
        pairs[key] = row
    return dict(
        n=info["n"],
        total=info["eligible"],
        markets=len(info["markets"]),
        events=info["events"],
        models=model,
        pairs=pairs,
        severe=dict(
            events=raw["severity"]["events"],
            issued=delta(raw["severity"]["issued"]["pair"]),
            adjusted=delta(raw["severity"]["adjusted"]["pair"]),
        ),
        replaceX={
            a: delta(raw["member"]["raw"]["change"][a + "/raw"])
            for a in ("word", "raw_word", "base", "candle")
        },
        against={
            k: delta(a["adjusted"]["diffs"]["word/" + k])
            for k in ("raw", "candle", "shape", "soft")
        },
    )


def results(development=False):
    out = family(["client"])
    if not development:
        out.update(family(["cohort", "early"]))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--development", action="store_true", help="Use the original markets only")
    args = p.parse_args()
    data = results(args.development)
    save("brief", {k: summary(r) for k, r in data.items()})
