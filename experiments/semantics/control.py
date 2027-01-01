"""Does W separate trajectories at the same volatility AND activity?
Reuse matching before adding the count criterion, without rematching after
applying a threshold. Each pair belongs to exactly one physical origin.
"""

from pathlib import Path
import sys, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import CACHE, GATE, utc, save
from exp.window import PERIODS
from language.tape import labels, prepare
from study.evidence import inputs, definition
from study.stats import write, paired
from context.learn import vocab
from semantics import score

DEST = CACHE / "matching"
ENDPOINTS = score.ENDPOINTS


def create(period, role):
    path = DEST / f"{period}-{role}.npz"
    if path.exists():
        return
    assets, start, end = definition(period, role)
    last = end - 3900 if period != "blind" else utc("2026-12-30T22:00")
    lex = vocab(period)

    def samples():
        for s in assets:
            b, t, u = inputs(period, role, s)
            ix = slice(np.searchsorted(t, start) - 79, np.searchsorted(t, last + 3900) + 1)
            x, k, a, c = prepare(b[ix], t[ix], u)
            yield s, dict(x=x, k=k, a=a, c=c, t=t[ix])

    assets, t, r = score.collect(samples(), lex, labels, start - 21600, last + 3900, GATE)
    book = score.dictionary(lex)
    ix = score.match(t, r)
    pair = ix.reshape(-1)
    values = r[pair].reshape(-1, 2, r.shape[1])
    prof = book[values[:, :, score.W].astype(int)]
    save(
        path,
        assets=np.asarray(assets),
        t=t[ix[:, 0] % len(t)],
        index=ix // len(t),
        r=values,
        p=prof,
        shape=ix.shape[0],
    )
    print(period, role, "pairs", len(ix), flush=True)


def merge(part, role):
    arrays = {}
    for month, period in enumerate(PERIODS if part == "history" else ["blind"]):
        with np.load(DEST / f"{period}-{role}.npz") as z:
            names = z["assets"]
            for k in ("t", "index", "r", "p"):
                arrays.setdefault(k, []).append(z[k])
            arrays.setdefault("fold", []).append(np.repeat(month, len(z["t"])))
    return dict(assets=names, **{k: np.concatenate(v) for k, v in arrays.items()})


def contrast(raw, j, tol):
    r = raw["r"]
    probs = raw["p"][:, :, j]
    t = raw["t"]
    choice = np.abs(probs[:, 0] - probs[:, 1]) >= 0.05
    qty = r[:, :, score.OBS.start]
    if tol:
        choice &= np.maximum(qty[:, 0], qty[:, 1]) <= tol * np.minimum(qty[:, 0], qty[:, 1]) + 1e-10
    order = np.argsort(-probs, axis=1)[choice]
    loc = np.nonzero(choice)[0]
    subset = lambda x: x[loc[:, None], order]
    if not len(loc):
        return {"n": 0}
    high, low = subset(r[:, :, score.Y.start + j]).astype("d").T
    prob1, prob0 = subset(probs).T
    # One element per same-time pair. Empty cells in the chronologically
    # resampled cross-section have zero weight under study.stats.paired.
    z = t[loc]
    clocks, idx, freq = np.unique(z, return_inverse=True, return_counts=True)
    row = np.empty(len(loc), "i")
    rank = np.argsort(z, kind="stable")
    row[rank] = np.arange(len(loc)) - np.repeat(np.cumsum(freq) - freq, freq)

    def matrix(x):
        grid = np.full((len(clocks), int(freq.max())), np.nan)
        grid[idx, row] = x
        return grid

    res = paired(matrix(low), matrix(high), clocks, step=300)
    # 'absolute' is high minus low; relative changes do not define the estimand.
    delta = high - low
    rem = []
    for k in range(len(raw["assets"])):
        keep = (raw["index"][loc] != k).all(1)
        if np.any(keep):
            rem.append(float(delta[keep].mean()))
    reports = []
    for month in np.unique(raw["fold"]):
        mask = raw["fold"][loc] == month
        reports.append([int(mask.sum()), float(delta[mask].mean()) if mask.any() else None])
    qa, qb = subset(qty).T
    return dict(
        n=len(loc),
        clock_count=len(clocks),
        high=high.mean(),
        low=low.mean(),
        difference=delta.mean(),
        predicted=(prob1 - prob0).mean(),
        frequency=[qa.mean(), qb.mean()],
        wins=(delta > 0).sum(),
        losses=(delta < 0).sum(),
        loo=[min(rem), max(rem)] if rem else None,
        months=reports,
        interval={k: v["absolute"] for k, v in res["blocks"].items()},
    )


def report(part, role):
    d = merge(part, role)
    result = dict(markets=d["assets"], pairs=len(d["r"]), tasks={})
    for j, key in enumerate(ENDPOINTS):
        out = result["tasks"][key] = {str(tol): contrast(d, j, tol) for tol in (0, 1.25, 1.10)}
        if j <= 1:
            for tag, a in out.items():
                print(
                    part,
                    role,
                    key,
                    tag,
                    a["n"],
                    round(a.get("difference", 0) * 100, 3),
                    np.round(np.array(a.get("interval", {}).get("168", [0, 0])) * 100, 2),
                    flush=True,
                )
    write(DEST / f"{part}-{role}.json", result)


if __name__ == "__main__":
    for part in ["blind", "history"]:
        for role in ["client", "sender"]:
            for p in PERIODS if part == "history" else ["blind"]:
                create(p, role)
            report(part, role)
