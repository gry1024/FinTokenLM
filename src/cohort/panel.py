"""Use the still-observable part of a screening cohort without survivorship filtering.

This is a market-data adapter. The standard rolling training scripts are
unchanged. The earlier replication has an independent QL_DATA root so its
calendar never splices a source month from a different research run.
"""

from __future__ import annotations
import json, sys, os, shutil, subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import CACHE, ROOT, BASE, utc, GATE, save
from cohort.archives import names
from cohort.early import EVAL, MONTHS, OUTFILE
from exp.window import PERIODS, date
from language.lexicon import Lexicon
from study.stats import write


def test_names(group):
    if group == "early":
        return json.loads(OUTFILE.read_text())["assets"]
    if group == "cohort":
        return names()
    raise ValueError(group)


def periods(group):
    return EVAL if group == "early" else PERIODS


def home(group):
    return CACHE / "early" / "run" / "field" if group == "early" else CACHE


def loc(group, s, m):
    return CACHE / group / "blocks" / f"{s}-{m}.npz"


def monthfile(group, s, period):
    with np.load(loc(group, s, period)) as z:
        return z["b"], z["t"]


def scale(b):
    u = np.median(b[1:, [11, 5, 4]], axis=0)
    hourly = np.linalg.norm(b[12:, 11].reshape(-1, 12), axis=1)
    u[0] = max(u[0], 0.05, 0.5 * np.median(hourly) / np.sqrt(12))
    u[1:] = np.maximum(u[1:], 1.0)
    return u


def retrieve(group, s, period, extra=False):
    """Require a full scale month. Return the history and valid hourly origins."""
    if not loc(group, s, period).exists():
        return None
    m = np.datetime64(period, "M")
    initial, t0 = monthfile(group, s, str(m - 4))
    if t0[0] != date(period, -4) + 300 or t0[-1] != date(period, -3):
        raise ValueError("incomplete scale month")
    u = scale(initial)
    last, stamp = monthfile(group, s, str(m - 1))
    now, t = monthfile(group, s, period)
    b = np.vstack([last[-372:], now])
    tt = np.concatenate([stamp[-372:], t])
    if np.any(np.diff(tt) != 300) or tt[371] != date(period):
        raise ValueError("clock discontinuity")
    hi = min(int(tt[-1]), date(period, 1))
    t = np.arange(date(period), hi - 3899, 3600, dtype="i8")
    if not len(t):
        return None
    j = np.searchsorted(tt, t)
    return (b, tt, u), j, t


def warm(group):
    if group != "early":
        return
    folder = home(group) / "year"
    folder.mkdir(parents=True, exist_ok=True)
    for s in BASE:
        for m in MONTHS:
            src = loc(group, s, m)
            if not src.is_file():
                raise ValueError(f"training file unavailable {s} {m}")
            dest = folder / src.name
            if not dest.exists():
                try:
                    os.link(src, dest)
                except OSError:
                    shutil.copy2(src, dest)
    print("earlier training root:", home(group), flush=True)


def training(group, step, device="cpu"):
    if group != "early":
        raise ValueError("use existing monthly fits for the additional markets")
    warm(group)
    env = dict(os.environ, QL_DATA=str(home(group).parent))
    jobs = {
        "word": ["src/study/calendar_training.py", *EVAL, "--device", device],
        "lex": ["src/study/calendar_training.py", *EVAL, "--device", device, "--prepare"],
        "levels": ["src/context/learn.py", *EVAL],
        "reader": ["src/cohort/fit_extra.py", "table", *EVAL],
        "same": ["src/cohort/fit_extra.py", "same", *EVAL, "--device", device],
    }
    subprocess.run([sys.executable, "-Bu", *jobs[step]], cwd=ROOT, env=env, check=True)


def lexicon(group, m):
    return Lexicon(home(group) / "walk" / m / "sequence" / "lexicon.npz")


def specs(group, m):
    items = {}
    for k in ("past", "vol", "risk", "ratio", "count", "cuts"):
        with np.load(home(group) / "combination" / m / (k + ".npz")) as v:
            items[k] = dict(v)
    return items


def arrays(group, m):
    panel = {}
    out = Path(home(group)) / "combination" / m
    for task in ("risk", "speed"):
        with np.load(out / (task + "-law.npz")) as z:
            panel[task] = {k: v[..., 2] for k, v in z.items()}
    return panel


def store(group):
    return CACHE / group / "forecasts"


def calendar(group, period):
    return np.arange(date(period), date(period, 1) - 3899, 3600, dtype="i8")


def complete(group, period):
    """No label imputation for a late delisting."""
    t = calendar(group, period)
    assets = test_names(group)
    mask = np.zeros((len(t), len(assets)), bool)
    for j, s in enumerate(assets):
        d = retrieve(group, s, period)
        if d is None:
            continue
        a = d[-1]
        mask[: len(a), j] = True
    return mask


def description(group):
    frames = [complete(group, m) for m in periods(group)]
    t = np.concatenate([calendar(group, m) for m in periods(group)])
    mask = np.vstack(frames)
    return dict(
        markets=test_names(group),
        periods=periods(group),
        origins=len(t),
        n=int(mask.sum()),
        hours=mask.sum(0),
        active=[int(m.any(0).sum()) for m in frames],
        counts=[int(m.sum()) for m in frames],
        panels=[int(mask[:, p::2].all(1).sum()) for p in range(2)],
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["cohort", "early"])
    p.add_argument("action", choices=["describe", "word", "lex", "levels", "reader", "same"])
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.action == "describe":
        info = description(a.group)
        print(info, flush=True)
        write(store(a.group) / "sample.json", info)
    else:
        training(a.group, a.action, a.device)
