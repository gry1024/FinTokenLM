"""Read frozen out-of-market forecasts and build a causal daily alarm schedule."""

from __future__ import annotations
import argparse
import base64
import csv
import gzip
import json
import os
from pathlib import Path
import sys

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from proof.read import holm
from recovery.read import paired
from recovery.schedule.calibrate import dataset, plan, recalibrate, KEY, PANELS, J

COMPARISONS = {
    "calibrated": [("gru_word", k) for k in ("all", "gru_word.orig", "gru_base", "gru_raw", "table")],
    "direct": [("direct_word", "all"), ("direct_word", "direct_base"), ("direct_raw", "all"),
               ("gru_word", "direct_word"), ("gru_raw", "direct_raw")],
}
REPLICATION = ("cohort", "early", "transfer")
MAIN = ("gru_word", "gru_base", "gru_raw", "direct_word", "direct_base", "direct_raw",
        "gru_word.orig", "table", "all", "v1_word", "v1_base", "v1_word.orig", "direct_ratio")
FOLLOWUP = {
    "main": ["v1_word/all", "v1_word/v1_base", "v1_word/direct_word", "v1_word/direct_raw"],
    "secondary": ["direct_word/direct_base", "direct_word/all", "gru_word/gru_base"],
}
DESCRIPTIVE = [("v1_word", k) for k in ("all", "v1_base", "direct_word", "direct_raw", "v1_word.orig",
                                       "gru_word", "table")]
DESCRIPTIVE += [("direct_word", k) for k in ("direct_shape", "direct_ratio", "direct_candle", "direct_raw")]
SHOW_CURVES = ("v1_word", "v1_base", "gru_word", "gru_base", "gru_raw",
               "direct_word", "direct_base", "direct_raw")


def contrast(z, left, right):
    result = paired(z, left["cost"], right["cost"])
    band = result["blocks"]["168"]
    return dict(minutes=result["absolute"], ci=band["absolute"], p=band["p"],
                percent=result["percent"], ci_pct=band["percent"])


def cut(z, i):
    return dict(asset=str(z["assets"][z["asset"][i]]), t=int(z["t"][i]),
                utc=str(np.datetime64(int(z["t"][i]), "s")), lower=int(z["lower"][i]), d=int(z["d"][i]),
                previous=float(z["previous"][i]))


def detail(z, p, q, log, old, new, i):
    d = cut(z, i)
    coeff = log["daily"][log["index"][i]]
    n = int(coeff[0])
    latest = int(z["t"][n-1]) + 3900 if n else None
    d.update(known=n, latest=latest, params=coeff[1:].tolist(), p=p[i].tolist(), q=q[i].tolist(),
             old=int(old["stay"][i]), new=int(new["stay"][i]), old_cost=int(old["cost"][i]),
             new_cost=int(new["cost"][i]), all_cost=5*(12-d["d"]))
    return d


def export(path, z, p, q, log, old, new):
    with path.open("w", encoding="utf8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["asset", "origin_utc", "t", "min_steps", "previous_ratio", "available_alarms",
                      "latest_maturity_s", *KEY, *["p"+str(j) for j in J], *["q"+str(j) for j in J],
                      "orig_slots", "new_slots", "actual_slots", "orig_cost", "new_cost", "full_cost"])
        for i in range(len(p)):
            r = detail(z, p, q, log, old, new, i)
            out.writerow([r["asset"], r["utc"], r["t"], r["lower"], r["previous"], r["known"],
                          r["latest"], *r["params"], *r["p"], *r["q"], r["old"], r["new"], r["d"],
                          r["old_cost"], r["new_cost"], r["all_cost"]])


def diagnostic(z, p, q, log, old, new):
    examples = {}
    diff = old["cost"] - new["cost"]
    for name, which in (("release", (old["stay"] == 12) & (new["stay"] < 12)),
                        ("extend", (old["stay"] < 12) & (new["stay"] == 12))):
        for tag, signed in (("save", diff > 0), ("lose", diff < 0)):
            valid = np.flatnonzero(which & signed)
            if len(valid):
                examples[name + "_" + tag] = detail(z, p, q, log, old, new, valid[0])
    days = log["days"].astype("datetime64[D]").astype("datetime64[M]")
    last = np.flatnonzero(np.r_[days[1:] != days[:-1], True])
    fitting = {str(days[i]): log["daily"][i].tolist() for i in last}
    # Every removed slot earns 5 if not required, loses 20 if required.
    pieces = []
    for j in J:
        omitted = new["stay"] < j
        owed = z["d"] >= j
        pieces.append(dict(j=int(j), omitted=int(omitted.sum()), short=int((owed & omitted).sum()),
                           saved=int(np.sum(5*omitted*(1-5*owed)))))
    return dict(examples=examples, by_step=pieces, month_end_fit=fitting,
                shortened=int((new["stay"] < old["stay"]).sum()),
                extended=int((new["stay"] > old["stay"]).sum()))


def pack(v, order, dtype="u1"):
    buf = np.asarray(v, dtype=dtype)[order]
    blob = gzip.compress(buf.tobytes(), compresslevel=6, mtime=0)
    return dict(dtype=buf.dtype.name, bytes=base64.b64encode(blob).decode("ascii"))


def run(group, csv_path=None, model="gru_word", web=None):
    z, curves = dataset(group)
    t, d, lower = z["t"], z["d"], z["lower"]
    base = plan(lower, d, np.ones((len(d), 12)))
    floor = plan(lower, d, (J <= lower[:, None]).astype(float))
    values = dict(all=base, floor=floor)
    diagnostics = {}
    packed_curves = {}
    if csv_path and model not in curves:
        raise ValueError(f"unknown method, choose from {list(curves)}")
    for key, p in curves.items():
        if csv_path and model != key:
            continue
        q, log = recalibrate(t, lower, d, p)
        old, new = plan(lower, d, p), plan(lower, d, q)
        if csv_path:
            export(csv_path, z, p, q, log, old, new)
            print(group, key, len(d), "->", csv_path)
            return
        values[key] = new
        if web is not None and key in SHOW_CURVES:
            # Upward rounding preserves the strict 20% decision. Keep the same
            # numerical tie convention as plan() in the 1e-10 neighbourhood.
            scaled = np.ceil(q * 10000).astype("<u2")
            scaled[(q > .2) & (q <= .2 + 1e-10)] = 2000
            if not np.array_equal((scaled > 2000).sum(1), new["stay"]):
                raise ValueError("web schedule threshold mismatch")
            packed_curves["q__" + key] = pack(scaled, z["original"], "<u2")
        if key not in ("floor_clock", "level"):
            values[key + ".orig"] = old
        if key in ("gru_word", "gru_raw", "direct_word", "direct_raw", "v1_word"):
            diagnostics[key] = diagnostic(z, p, q, log, old, new)

    models = {}
    for name, v in values.items():
        models[name] = v["summary"]
        if name != "all":
            models[name]["vs_full"] = contrast(z, v, base)
    comparisons = {}
    for pairs in COMPARISONS.values():
        for a, b in pairs:
            comparisons[a + "/" + b] = contrast(z, values[a], values[b])
    for a, b in DESCRIPTIVE:
        comparisons[a + "/" + b] = contrast(z, values[a], values[b])
    dates = t.astype("datetime64[s]").astype("datetime64[M]")
    monthly = {}
    for m in np.unique(dates):
        use = dates == m
        monthly[str(m)] = dict(n=int(use.sum()),
                               cost={k:float(values[k]["cost"][use].mean()) for k in MAIN})
    summary = dict(n=len(d), hours=len(np.unique(t)), mean_d=float(d.mean()),
                   at_end=int((d==12).sum()), models=models, comparisons=comparisons,
                   monthly=monthly, diagnostics=diagnostics)
    if group == "prior":
        summary["followup"] = {}
        for family_name, names in FOLLOWUP.items():
            adj = holm([comparisons[name]["p"] for name in names])
            summary["followup"][family_name] = {
                k: dict(holm=v, positive=bool(v < .05 and comparisons[k]["ci"][0] > 0),
                        negative=bool(v < .05 and comparisons[k]["ci"][1] < 0))
                for k, v in zip(names, adj)}
    if web is not None:
        order = z["original"]
        cols = {k:pack(z[k], order, "<u4" if k=="t" else "u1") for k in ("t", "asset", "d", "lower")}
        cols.update({k:pack(v["stay"] * 5, order) for k,v in values.items()})
        cols.update(packed_curves)
        web[group] = dict(n=len(d), months=z["months"], assets=z["assets"].tolist(), columns=cols)
    return summary


def emit(web, out):
    for group, data in web.items():
        data["stats"] = dict(out["panels"][group], family=out.get("family", {}))
        body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        path = Path(__file__).with_name(f"web-{group}.js")
        path.write_text(f'globalThis.QData["calplan/{group}"]=' + body + ";\n", encoding="utf8")
        print(path, data["n"], "rows", path.stat().st_size, "bytes")


def family(panels):
    result = {}
    for key, pairs in COMPARISONS.items():
        rows = {}
        for a, b in pairs:
            name = a + "/" + b
            c = [panels[g]["comparisons"][name] for g in REPLICATION]
            rows[name] = dict(p_max=max(z["p"] for z in c), low=min(z["ci"][0] for z in c),
                              high=max(z["ci"][1] for z in c))
        for v, p in zip(rows.values(), holm([x["p_max"] for x in rows.values()])):
            v.update(holm=p, positive=bool(v["low"] > 0 and p < .05),
                     negative=bool(v["high"] < 0 and p < .05))
        result[key] = rows
    return result


def show(group, r):
    print(group, r["n"], "alarms", r["hours"], "UTC hours")
    print("method                   stay    short    extra     cost     RPS      min saved v full (95% CI)")
    for k, m in r["models"].items():
        ci = m["vs_full"]["ci"] if "vs_full" in m else (0, 0)
        print(f"{k:22}{m['plan']:8.2f} {m['short']:7.3f} {m['extra']:8.2f} {m['cost']:8.3f} "
              f"{m['rps']:8.5f}  {m['min_saved']:+6.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    for k, v in r["comparisons"].items():
        print(f"{k:30} {v['minutes']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]   p={v['p']:.6f}")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", choices=(*PANELS,"prior"))
    parser.add_argument("--json", type=Path)
    parser.add_argument("--csv", type=Path, help="one model, all origins")
    parser.add_argument("--model", default="gru_word", help="used only with --csv")
    parser.add_argument("--web", action="store_true", help="write web-GROUP.js in this directory")
    args = parser.parse_args()
    if args.csv and (not args.group or args.json or args.web):
        parser.error("for --csv choose one group and omit --json and --web")
    panels = {}
    web = {} if args.web else None
    for group in [args.group] if args.group else PANELS:
        panels[group] = run(group, args.csv, args.model, web)
        if args.csv:
            return
        show(group, panels[group])
        if "followup" in panels[group]:
            print(json.dumps(panels[group]["followup"], indent=2))
    out = dict(panels=panels)
    if all(k in panels for k in REPLICATION):
        out["family"] = family(panels)
        for rows in out["family"].values():
            for k, v in rows.items():
                print(f"{k:30} Holm={v['holm']:.6f}  better={v['positive']}  worse={v['negative']}")
    if args.json:
        args.json.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
                             encoding="utf8")
    if args.web:
        emit(web, out)


if __name__ == "__main__":
    main()
