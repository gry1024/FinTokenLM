"""Pack only previously settled BTC diagnostics and public FIL prints for #replay."""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from studio.archive import ROOT, emit


def utc(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


def fil_series():
    directory = ROOT / "experiments/portfolio/cross"
    seconds, bars = [], {}
    venues = ("Binance", "Bybit")
    # Keys are the first second for VWAP, the *exclusive end* for the 15s close.
    with (directory / "seconds.csv").open(encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row["asset"] == "FIL":
                pair = [utc(row["utc_start"])]
                for venue in venues:
                    v = row[f"{venue}_vwap"]
                    pair.extend((float(v) if v else None,
                                 int(row[f"{venue}_n"]), float(row[f"{venue}_q"])))
                seconds.append(pair)
    with (directory / "bars.csv").open(encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row["asset"] == "FIL":
                bucket = bars.setdefault(utc(row["utc_end"]), {})
                bucket[row["venue"]] = [float(row["close"]), int(row["n"]), float(row["q"])]
    return dict(seconds=seconds, closes=[[t, *v["Binance"], *v["Bybit"]]
                                         for t, v in sorted(bars.items())])


def build():
    rows = json.loads((ROOT / "experiments/diagnosis/results/audit.json").read_text(encoding="utf-8"))
    full = [r for r in rows if r["history"] == 288]
    btc = [r for r in full if r["symbol"] == "BTC"]
    kava = min((r for r in full if r["symbol"] == "KAVA"), key=lambda r: r["origin"])
    peak = kava["steps"][kava["peak"]]
    contrast = dict(origin=kava["origin"], actual=kava["actual"], minimum=kava["oracle"]["minimum"],
                    i=peak["codes"][0], n=peak["n_support"])
    interventions = []
    for episode in [*btc, kava]:
        highest = episode["steps"][episode["peak"]]["codes"][0]
        onset = next(step["slot"] for step in episode["steps"]
                     if step["measured"] and step["codes"][0] >= highest)
        for check in episode["prefixes"]:
            if "only_i_crps" not in check:
                continue
            interventions.append(dict(
                asset=episode["symbol"], origin=episode["origin"],
                through=episode["origin"] + check["prefix"] * 300,
                relative=check["prefix"] - onset, peak=highest,
                i=check["only_i_crps"], ipd=check["only_ipd_crps"],
                ipdw=check["remaining_reforecast_crps"]))
    return emit("incident", dict(btc=btc, contrast=contrast, fil=fil_series(),
                                 interventions=interventions))


if __name__ == "__main__":
    print("incident", build())
