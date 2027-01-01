"""One inspectable source for the real-time score tables and browser.

The JS payload has no model decisions: the page recomputes paired scores from
the same rows that the spreadsheet reader receives. Rebuild from the original
time-stamped issuer / exchange records with --refresh, including missed rounds.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import ROOT
from studio.archive import emit
from study.record import Observation, Trial
from study.field_results import run
from study.desk_score import score

DEFAULT = ROOT / "data/results/forward"
OUTCOMES = ["rv", "net", "count", "ratio"]


def rows(folder, trial, source, name, key):
    double = key == "desk"
    prefix = source.folder.name
    csvname = "desk" if double else name
    outcome = lru_cache(2)(source.realized)
    with gzip.open(folder / f"{csvname}.csv.gz", "rt", newline="") as f:
        stream = csv.DictReader(f)
        if double:
            names = stream.fieldnames
            cols = names[6:11] + names[13:-1]
            n_codes = 5
        else:
            cols = stream.fieldnames[12:]
            n_codes = next(j for j, k in enumerate(cols) if k.startswith("p_"))
        series = {}
        for d in stream:
            if double and d["group"] != prefix:
                continue
            t = (
                int(d["t"])
                if double
                else int(
                    datetime.fromisoformat(d["origin_utc"]).replace(tzinfo=timezone.utc).timestamp()
                )
            )
            i = source.names.index(d["asset"])
            known = t in trial.ready
            if t not in series:
                rec = trial.issued[t]
                series[t] = dict(
                    issued=rec["issued_ms"],
                    observed=source.actual[t]["asof_ms"] if known else None,
                    hash=rec["pred"],
                    rows=[None] * len(source.names),
                )
            if known:
                actual = outcome(t)
                values = [float(actual[k][i]) for k in OUTCOMES]
            else:
                values = [None] * len(OUTCOMES)
            series[t]["rows"][i] = values + [
                int(d[k]) if j < n_codes else float(d[k]) for j, k in enumerate(cols)
            ]
    return dict(
        name=name,
        group=prefix,
        key=key,
        csv=csvname,
        folder=str(trial.folder.relative_to(ROOT)),
        assets=source.names,
        gates=source.gates,
        units=source.scales[:, 0],
        columns=OUTCOMES + [k.removeprefix("p_") for k in cols],
        codes=cols[:n_codes],
        records=series,
    )


def archive(folder=DEFAULT, refresh=False, until=None):
    if refresh:
        until = until or int(time.time())
        sessions = run(ROOT, folder, until, audit=True)["sessions"]
        desks = score(until, folder)
    else:
        s = json.loads((folder / "scores.json").read_text())
        until = s["cutoff"]
        sessions = s["sessions"]
        desks = json.loads((folder / "desk.json").read_text())
    sources = {key: Observation(ROOT / key) for key in ("live", "pair")}
    for group in sources:
        sessions[group + "_desk"] = desks[group]
    overview = dict(until=until, trials={})
    for name, data in sessions.items():
        group, _, key = name.partition("_")
        source = sources[group]
        trial = Trial(source, key, until)
        payload = rows(folder, trial, source, name, key)
        summary = {k: v for k, v in data.items() if not k.endswith(("hour", "all"))}
        overview["trials"][name] = summary
        print("ledger", name, len(payload["records"]), emit("ledger/" + name, payload))
    from studio.shared import attach
    attach(folder, sources["pair"], overview, OUTCOMES)
    from prior.judge import attach as register_mix
    register_mix(folder, sources["live"], overview)
    print("ledger summary", emit("ledger/index", overview))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--until", type=int)
    parser.add_argument("--refresh", action="store_true")
    a = parser.parse_args()
    archive(a.out, a.refresh, a.until)
