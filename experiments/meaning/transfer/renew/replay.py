"""Prequential, settled-label decoder update. Requires only Python and NumPy."""

from __future__ import annotations
import argparse
from pathlib import Path
import sys, json, csv
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[3]) / _sub)) if (Path(HERE.parents[3]) / _sub).is_dir() else None
from meaning.transfer import read
from proof.read import Calendar, holm
from meaning.read import STARTS

DAY = 86400
WINDOW = 28 * DAY
SITES = ("W", "C", "V", "U", "Q", "D", "P", "mean")
TESTS = (
    "daily_W/fixed_W",
    "daily_C/fixed_C",
    "daily_W/daily_C",
    "daily_V/daily_W",
    "daily_U/daily_V",
    "daily_U/daily_Q",
)


def score(y, p):
    v = (y - p) ** 2
    return np.mean([v[:, i:j].mean(1) for i, j in zip(STARTS, STARTS[1:])], axis=0)


def forecast(t, code, a, truth, prior, tick, local):
    clock = t // DAY * DAY
    if tick == "monthly":
        clock = t.astype("datetime64[s]").astype("datetime64[M]").astype("datetime64[s]").astype("i8")
    start, where, size = np.unique(clock, return_index=True, return_counts=True)
    k = len(prior)
    values = a.astype("i8") * k + code if local else code
    levels = (int(a.max()) + 1) * k if local else k
    n = np.zeros(levels, dtype="i8")
    m = np.zeros((levels, 22), dtype="i8")
    p = np.empty(truth.shape, dtype="d")
    trace = []
    past = observed = 0
    history = []
    for d, j, b in zip(start, where, size):
        first = np.searchsorted(t, d - WINDOW)
        stop = np.searchsorted(t, d - 3900, side="right")
        # The excluded time at d-3600 has five minutes of outcome left.
        assert stop <= j
        for x, v, sign in ((observed, stop, 1), (past, first, -1)):
            q = values[x:v]
            np.add.at(n, q, sign)
            np.add.at(m, q, sign * truth[x:v])
        past, observed = first, stop
        assert n.sum() == stop - first
        if local:
            q = values[j : j + b]
            row = np.rint(10000 * (256 * prior[code[j : j + b]] + m[q]) / (256 + n[q, None])) / 10000
            p[j : j + b] = row
        else:
            table = np.rint(10000 * (256 * prior + m) / (256 + n[:, None])).astype("<u2")
            p[j : j + b] = table[code[j : j + b]] / 10000
            history.append(table)
        trace.append(
            dict(
                date=str(np.datetime64(int(d), "s"))[:10],
                t=int(d),
                start=int(j),
                latest=int(t[stop - 1] + 3900) if stop > first else None,
                earned=int(stop - first),
                size=int(b),
            )
        )
    return p, trace, history


def run(save):
    z = read.load()
    t, a = z["t"].astype("i8"), z["asset"]
    d = read.dictionary()
    truth = np.unpackbits(z["labels"], count=66, axis=1)[:, 44:].astype("i4")
    arms = z["arms"].tolist()
    names = z["assets"].tolist()
    cal = Calendar(dict(assets=names, hours=len(np.unique(t))), z, 168)
    losses, archive, alph = {}, None, None
    u = t >= int(np.datetime64("2026-09-01", "s").astype("i8"))
    mean = []
    for arm in SITES:
        if arm == "mean":
            code = np.zeros(len(t), dtype="i8")
            prior = d[arm][None, -22:]
        else:
            code = z["codes"][:, arms.index(arm)].astype("i8")
            prior = d[arm][:, -22:]
        for tick in ("fixed", "daily", "monthly", "local"):
            if tick == "fixed":
                p = prior[code]
            else:
                p, trace, h = forecast(t, code, a, truth, prior, tick, tick == "local")
                if arm == "W" and tick == "daily":
                    archive = trace
                    alph = np.asarray(h)
            loss = score(truth, p)
            losses[tick + "_" + arm] = loss
            mean.append(
                dict(
                    arm=arm,
                    mode=tick,
                    n=len(t),
                    brier=loss.mean(),
                    after_aug=loss[u].mean(),
                    rv13=((truth[:, 4] - p[:, 4]) ** 2).mean(),
                )
            )
    extra = [
        "monthly_W/fixed_W",
        "monthly_W/monthly_C",
        "local_W/fixed_W",
        "local_W/local_C",
        "daily_W/local_W",
        "daily_W/daily_mean",
        "daily_W/daily_D",
        "daily_W/daily_Q",
        "daily_W/daily_P",
        "daily_W/monthly_W",
        "daily_V/fixed_V",
        "daily_U/fixed_U",
        "daily_C/daily_mean",
    ]
    tests = {}
    for name in [*TESTS, *extra]:
        x, b = name.split("/")
        tests[name] = cal.paired(losses[x], losses[b])
    for k, p in zip(TESTS, holm([tests[k]["blocks"]["168"]["p"] for k in TESTS])):
        tests[k].update(adjusted=p, pass_test=p < 0.05 and tests[k]["blocks"]["168"]["percent"][0] > 0)
    for k, v in tests.items():
        print(
            k,
            round(v["percent"], 4),
            np.round(v["blocks"]["168"]["percent"], 4),
            v.get("adjusted", ""),
            v.get("pass_test", ""),
        )
    if save:
        (HERE / "summary.json").write_text(
            json.dumps(dict(records=len(t), days=len(archive), results=tests), indent=1, allow_nan=False)
            + "\n"
        )
        for name, rows in (("brier", mean), ("calendar", archive)):
            with (HERE / (name + ".csv")).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        (HERE / "W.u16").write_bytes(alph.tobytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    run(p.parse_args().save)
