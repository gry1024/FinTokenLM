"""Small, lazily loaded UI datasets. All predictive inputs are separate from labels."""

from __future__ import annotations
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.market import utc, CACHE
from studio.archive import emit
from meaning.wire.read import verify, closed as wire_cells
from studio.scale import scales
from meaning.extension.read import verify as check_extra
from meaning.latequery.questions import events, original
from meaning.read import losses
from meaning.revision.read import evaluation

FOLDER = ROOT / "experiments/meaning"


def get(file):
    return json.loads((FOLDER / file).read_bytes())


def paired_actual(q, unit):
    # The first price is the close just before the two-hour display.
    r = np.diff(np.log(q[:, 4])) * 10000
    vol0 = np.linalg.norm(r[:240]) / unit[0]
    vol1 = np.linalg.norm(r[260:]) / unit[0]
    n0, n1 = q[1:241, 5].sum(), q[261:, 5].sum()
    avg = np.sqrt(12)
    ratio = (vol1 + 0.1 * avg) / (vol0 + 0.1 * avg)
    speed = (n1 + 2.4 * unit[2]) / (n0 + 2.4 * unit[2])
    body = np.log(q[-1, 4] / q[260, 4]) * 10000 / (vol1 + 0.1) / unit[0]
    flow = q[261:, 7].sum() / (q[261:, 6].sum() + 0.1 * unit[1])
    peak = np.abs(r[260:]).max() / (vol1 + 0.1) / unit[0]
    return [ratio, speed, body, flow, peak], [vol0 * unit[0], vol1 * unit[0], n0, n1]


def swap_data():
    urls = get("challenge/examples.json")
    summary = get("challenge/coverage.json")
    with (FOLDER / "challenge/exchange.csv").open() as f:
        rows = list(csv.DictReader(f))
    result = {}
    for g, pair in urls.items():
        for v in pair:
            # Keep the chronology and label definitions of the original swap study.
            t = utc(v["utc"][:-1])
            v["t"] = t
            cache = FOLDER / "challenge" / ("trace-" + g + "-" + str(t) + ".npz")
            if not cache.exists():
                from cohort import panel

                asset = v["market"]
                month = np.datetime64(v["utc"][:7], "M")
                clips = []
                for date in (month - 1, month):
                    src = CACHE / g / "cells" / f"{asset}-{date}.npz"
                    with np.load(src) as f:
                        cells = f["g"]
                    times = cells[:, 0] * 15
                    clips.append(cells[(times >= t - 3615) & (times < t + 3900), :8])
                raw = np.vstack(clips)
                assert len(raw) == 501
                b, _ = panel.monthfile(g, asset, str(month - 4))
                np.savez_compressed(cache, g=raw, unit=panel.scale(b))
            with np.load(cache) as z:
                quote = z["g"]
                v["trace"] = np.round(1e4 * np.log(quote[1:, 4] / quote[0, 4]), 3)
                v["lots"] = quote[1:, 5].astype(int)
                v["unit"] = z["unit"]
                v["outcome"], v["market_stats"] = paired_actual(quote, v["unit"])
            v["raw"] = [r["prob"] for r in v["targets"].values()]
            v["actual"] = [r["reality"] for r in v.pop("targets").values()]
        scores = {
            r["task"]: float(r["pct"]) for r in rows if r["group"] == g and r["sample"] == "matched"
        }
        result[g] = dict(pair=pair, matched=summary[g]["matched"], scores=scores, n=summary[g]["n"])
    return result


def exchange(tab):
    out = {}
    with np.load(FOLDER / "exchange/panel.npz") as z:
        for name in ("source", "local"):
            y = np.unpackbits(z[name + "_labels"], axis=1, count=66)
            codes = z[name + "_codes"]
            cols = {k: tab[k][v] for k, v in zip(z["arms"], codes.T)}
            cols["mean"] = tab["mean"]
            probs = {k: v.astype(float) / 10000 for k, v in cols.items()}
            obs = dict(t=z["t"], asset=z["asset"], previous=np.zeros(len(y)))
            meta = dict(
                n=len(y), hours=len(np.unique(obs["t"])), assets=z["assets"].tolist(), months=["2026-12"]
            )
            parts = {k: losses(x, y) for k, x in probs.items()}
            event = {k: ((x - y) ** 2).sum(0) for k, x in probs.items()}
            out[name] = evaluation(meta, obs, parts, event, ["W/C", "W/S", "W/mean", "W/H"], y)
    return out


def pack():
    lab = get("windows.json")["panels"]
    release = lab["blind"]
    labels = release["fields"]
    tab = {}
    for k in ["W", "C", "S", "H", "mean"]:
        f = (FOLDER if k == "W" else FOLDER / "wire") / (k + ".u16")
        tab[k] = np.fromfile(f, "<u2").reshape(-1, 66)
    lab.update(exchange(tab))
    joint = {}
    if (FOLDER / "revision/results/report.json").exists():
        new = get("revision/results/report.json")
        joint = new["joint"]
        lab.update(new["panels"])
    for d in lab.values():
        d.pop("fields", None)
        d["pairs"] = {
            k: {
                h: {u: stats[u] for u in ("percent", "ci", "monthly", "p", "wins", "assets")}
                for h, stats in parts.items()
                if h in ("all", "60", "5", "15", "60_no_jump", "no_jump")
            }
            for k, parts in d["pairs"].items()
        }
    data = dict(panels=lab, swap=swap_data(), keys=labels, table=tab, joint=joint)
    print("signal", emit("signal", data))
    wire = verify()
    scale = {}
    for r in wire["rounds"]:
        if r["status"] == "settled":
            cells = wire_cells(r["t"], get(f"wire/ledger/pred/{r['t']}.json")["inputs"])
            scale[r["t"]] = r["scale"] = scales(cells)
    if (FOLDER / "extension/version.json").exists():
        extra = check_extra()
        _, _, _, codes = original("blind")
        with np.load(FOLDER / "latequery/blind.npz") as z:
            y = events(z["stats"].astype(float))
            y[z["edits"]] = events(z["exact"])
        extra["observed"] = [
            dict(n=int(np.sum(codes[:, 0] == k)), yes=y[codes[:, 0] == k].sum(0)) for k in range(32)
        ]
        for r in extra["rounds"]:
            if r["t"] in scale and "yes" in r:
                r["scale"] = scale[r["t"]]
        if extra["issued"]:
            wire["extra"] = extra
    print("wire", wire["issued"], emit("wire", wire))


if __name__ == "__main__":
    pack()
