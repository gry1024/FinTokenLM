"""One external check of the previously frozen memory specification.

Panel-specific adapters only. The first half, the second half and these
other markets never contribute calibration records to one another.
"""

from __future__ import annotations

import json
import resource
import time

import numpy as np

from daily import replay
from feedback import baseline
from keys import continuous
from local import local, update
from stage4 import address, local_control, soft_centers
from tape import CACHE, OUT, PERIODS, ROOT, align, book, controls, issues, stats
from validate import MAIN, contrast, fmt, utility

PANEL = CACHE / "cohort"
TEMP = OUT / "transfer"
TEMP.mkdir(exist_ok=True, parents=True)


def raw(sym, month):
    def blocks(k):
        with np.load(PANEL / "blocks" / f"{sym}-{np.datetime64(month, 'M') + k}.npz") as z:
            return z["b"], z["t"]

    ref, _ = blocks(-4)
    u = np.median(ref[1:, [11, 5, 4]], axis=0)
    hours = np.linalg.norm(ref[12:, 11].reshape(-1, 12), axis=1)
    u[0] = max(u[0], 0.05, 0.5 * np.median(hours) / np.sqrt(12))
    u[1:] = np.maximum(u[1:], 1.0)
    prev, t1 = blocks(-1)
    now, t2 = blocks(0)
    return np.vstack([prev[-372:], now]), np.r_[t1[-372:], t2], u


def rows(month):
    folder = PANEL / "forecasts" / month
    with np.load(folder / "v1.npz") as z:
        t = z["t"]
        p = z["p__raw"].astype(float)
        actual = z["y"]
        y = np.where(np.isfinite(actual), actual > 1.0, np.nan)
        assets = z["assets"]
        if not np.array_equal(np.isfinite(y), np.isfinite(p)):
            raise ValueError("inconsistent V1 archive")
    lex = book(month)
    specs = controls(month)
    cells = {
        key: np.zeros(p.shape + (size,), dtype=typ)
        for key, size, typ in [
            ("w", 12, "u1"),
            ("shape", 12, "u1"),
            ("x", 64, "f"),
            ("z", 66, "f"),
        ]
    }
    for j, s in enumerate(assets):
        ix = np.isfinite(p[:, j])
        if ix.any():
            d = issues(raw(s, month), t[ix], lex, specs)
            for key in cells:
                cells[key][ix, j] = d[key]
    ok = np.isfinite(y)
    with np.load(folder / "context.npz") as z:
        assert np.array_equal(t, z["t"]) and np.array_equal(assets, z["assets"])
        for name, key in [("w", "id__word"), ("shape", "id__shape")]:
            if not np.array_equal(cells[name][..., -1][ok], z[key][ok]):
                raise ValueError("alignment with original issuer failed")
    match = align(month, PERIODS[0])
    zsoft = soft_centers(dict(t=t, **cells))["zsoft"]
    scaled = continuous(cells, "x")
    np.savez(
        TEMP / (month + ".npz"),
        t=t,
        assets=assets,
        p=p,
        y=y,
        zsoft=zsoft,
        x=scaled,
        w_id=match["w"][cells["w"]].astype("u1"),
        shape_id=match["shape"][cells["shape"]].astype("u1"),
    )


def load():
    chunks = {}
    previous = None
    for month in PERIODS:
        path = TEMP / (month + ".npz")
        if not path.is_file():
            rows(month)
        with np.load(path) as z:
            if previous is not None:
                assert np.array_equal(previous, z["assets"])
            previous = z["assets"]
            for k in ("t", "p", "y", "w_id", "shape_id"):
                chunks.setdefault(k, []).append(z[k])
    return dict(assets=previous, **{k: np.concatenate(v) for k, v in chunks.items()})


def feature(key):
    batches = []
    for m in PERIODS:
        with np.load(TEMP / (m + ".npz")) as z:
            batches.append(z[key])
    return np.concatenate(batches)


def compute(d):
    t, p, y = d["t"], d["p"], d["y"]
    _, daily, _ = replay(t, p, y)

    def fast(slow):
        # Missing settled records must contribute neither residual nor Fisher
        # information. Keep their original blank positions for scores.
        fed = baseline(t, np.nan_to_num(daily), np.nan_to_num(y), half=72, daily=slow)
        return np.where(np.isfinite(daily), fed, np.nan)

    delayed = fast(True)
    quick = fast(False)
    q = local_control(d, quick)
    out = dict(raw=p, daily=daily, delayed=delayed, quick=quick, local=q)
    for key in ("w", "shape", "zsoft", "x"):
        h = address(d, key) if key in ("w", "shape") else feature(key)
        out[key] = local(q, update(t, q, y, h), "other")
        del h
    return out


def run():
    stamp = time.monotonic()
    d = load()
    t, y, p = d["t"], d["y"], d["p"]
    print("ready", np.count_nonzero(np.isfinite(y)), flush=True)
    out = compute(d)
    np.savez(TEMP / "predictions.npz", assets=d["assets"], t=t, y=y, **out)
    loss = {k: (v - y) ** 2 for k, v in out.items()}
    tests = list(MAIN) + [
        ("daily", "raw"),
        ("delayed", "daily"),
        ("quick", "daily"),
        ("quick", "delayed"),
        ("local", "quick"),
        ("w", "daily"),
        ("w", "raw"),
        ("w", "shape"),
        ("w", "x"),
        ("shape", "local"),
        ("zsoft", "local"),
        ("x", "local"),
    ]
    pairs = {a + "/" + b: contrast(loss[a], loss[b], t, (a, b) in MAIN) for a, b in tests}
    primary = [pairs[a + "/" + b] for a, b in MAIN]
    for r, v in zip(primary, stats.holm([r["p"] for r in primary])):
        r["holm"] = v
    ok = np.isfinite(y)
    assert all(np.array_equal(ok, np.isfinite(v)) for v in out.values())
    high = p >= 0.2
    hit = contrast(np.where(high, loss["w"], np.nan), np.where(high, loss["local"], np.nan), t)
    cost = {k: np.where(ok, utility(out[k], y), np.nan) for k in ("w", "local")}
    change = out["w"] - out["local"]
    use = dict(
        meanAbs=np.nanmean(abs(change)),
        aboveOne=int((abs(change) > 0.01).sum()),
        alerts=int(((out["w"] >= 0.2) != (out["local"] >= 0.2)).sum()),
        expenseW=int(np.nansum(cost["w"])),
        expenseBaseline=int(np.nansum(cost["local"])),
        contrast=contrast(cost["w"], cost["local"], t),
    )
    result = dict(
        n=int(ok.sum()),
        eligible=ok.size,
        events=int(np.nansum(y)),
        assets=d["assets"],
        assetHours=ok.sum(0),
        start=t[0],
        end=t[-1],
        hours=len(t),
        brier={k: np.nanmean(v) for k, v in loss.items()},
        pairs=pairs,
        high=hit,
        use=use,
    )
    (ROOT / "new.json").write_text(
        json.dumps(fmt(result), separators=(",", ":"), allow_nan=False)
    )
    for k, v in pairs.items():
        print(k, round(v["pct"], 4), np.round(v["ci"], 4), v["wins"])
    print(
        "time",
        round(time.monotonic() - stamp, 3),
        "MiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    )


if __name__ == "__main__":
    run()
