"""What happens to signed displacement between X, the dense teacher and W?

A retrospective mechanism probe, not a search for new alarms. Fit the same scalar
readout after each representation and keep its downstream reader fixed.
"""

from __future__ import annotations

from panel import GROUPS, H, read, periods, lexicon, candle_sources
from run import RESULTS, write
from bridge import Contrast, shift
from impulse import estimate, exposure, scores
from study.stats import paired, holm
import numpy as np
from threadpoolctl import threadpool_limits
import sys


def recover(v, u):
    d = v["plain"][H:].astype(float).mean(2)
    test = u["plain"][H:].astype(float).mean(2)
    yield "direct", d, test, d, test
    for k in ("x", "z"):
        x, y = v[k][H:].astype(float), u[k][H:].astype(float)
        a = x.reshape(d.size, -1)
        mean, sd = a.mean(0), a.std(0).clip(0.015)
        z = (a - mean) / sd
        # Fixed standardized ridge, no future outcomes used to decode the current direction.
        beta = np.linalg.solve(
            z.T @ z + 1.0e-3 * len(z) * np.eye(z.shape[1]), z.T @ (d.ravel() - d.mean())
        )

        def project(s):
            return (s - mean) / sd @ beta + d.mean()

        yield k, d, test, project(x), project(y)
    for k in ("w", "shape"):
        h = v[k][H:].ravel()
        n = np.bincount(h, minlength=32)
        value = np.bincount(h, weights=d.ravel(), minlength=32)
        table = np.divide(value, n, out=np.full_like(value, d.mean()), where=n > 0)
        yield k, d, test, table[v[k][H:]], table[u[k][H:]]


def analyze(group):
    rows = []
    for m in periods(group):
        v, u, d = [read(group, m, k) for k in ("fit", "send", "receiver")]
        for k, pool in [("fit", v), ("send", u)]:
            pool["plain"] = candle_sources(group, m, k)["plain"]
        profile = lexicon(group, m).d["book"]
        model = Contrast(v, {k: d[k] for k in ("t", "p", "x", "z", "market")})
        rate = np.pi / (np.sqrt(3) * model.e.std())
        losses = {"X": np.square(d["p"] - d["y"])}
        checks = {}
        for key, train, test, fit, forecast in recover(v, u):
            checks[key] = dict(
                sse=np.square(test - forecast).sum(),
                sst=np.square(test - train.mean()).sum(),
                market_sse=np.square((test - forecast).mean(1)).sum(),
                market_sst=np.square(test.mean(1) - train.mean()).sum(),
            )

            def plain(a):
                return dict(plain=np.pad(a, ((H, 0), (0, 0)))[..., None])

            spec = estimate(model, plain(fit), "fixed5", profile)
            cue = scores(plain(forecast), "fixed5", profile, spec)[H:].mean(1)
            q = shift(d["p"], cue[:, None] - exposure(model, spec), rate)
            losses[key] = np.square(q - d["y"])
        rows.append((d["t"], losses, checks))
        print(group, m, flush=True)
    t = np.concatenate([r[0] for r in rows])
    loss = {k: np.vstack([r[1][k] for r in rows]) for k in rows[0][1]}
    with np.load(RESULTS / group / "hourly.npz") as z:
        if not np.array_equal(z["t"], t):
            raise ArithmeticError("clock")
        loss["W_raw"] = np.square(z["W"] - z["y"])
        idx = z["models"].tolist().index("D5")
        np.testing.assert_allclose(
            z["hourly_loss"][:, idx], np.nansum(loss["direct"], axis=1), atol=1e-12, rtol=0.0
        )
    summary = []
    for k in rows[0][2]:
        a = {stat: sum(r[2][k][stat] for r in rows) for stat in rows[0][2][k]}
        r = dict(
            group=group,
            representation=k,
            direction_r2=1 - a["sse"] / a["sst"],
            mean_r2=1 - a["market_sse"] / a["market_sst"],
        )
        for b in ("X", "direct", "z"):
            p = paired(loss[k], loss[b], t, blocks=(168,))
            lo, hi = p["blocks"]["168"]["percent"]
            r.update({f"{b}_gain": p["percent"], f"{b}_lo": lo, f"{b}_hi": hi})
        print(k, *[round(r[x], 4) for x in ("direction_r2", "mean_r2", "X_gain", "X_lo", "X_hi")])
        summary.append({**r, **a})
    write(RESULTS / group / "channel.csv", summary)
    selected = []
    for k in ("X", "W_raw", "z", "shape", "direct"):
        q = paired(loss["w"], loss[k], t, blocks=(168,))
        ci = q["blocks"]["168"]
        selected.append(
            dict(
                group=group,
                reference=k,
                n=q["n"],
                gain=q["percent"],
                lo=ci["percent"][0],
                hi=ci["percent"][1],
                p=ci["p"],
                holm="",
            )
        )
    if group == "early":
        for r, p in zip(selected, holm([d["p"] for d in selected])):
            r["holm"] = p
    write(RESULTS / group / "channel_contrasts.csv", selected)


if __name__ == "__main__":
    with threadpool_limits(1):
        for g in sys.argv[1:] or GROUPS:
            analyze(g)
