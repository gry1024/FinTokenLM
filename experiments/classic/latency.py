"""Time the simplest four deployable readers with a common 24 h in-memory tape.

Standalone after generating the historical input cache. No writes besides the
local summary. The reader used here is fit with the exact estimation function.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from experiment import CLIENTS, HERE, trained, year
from engine.codec import assign
from language.lexicon import project
from language.tape import clock, raw_features
from threadpoolctl import threadpool_limits
from reader import LAGS, logit


def state(b, unit, rich):
    """For each market, compute only end-of-period material actually required."""
    v = (b[:, :, 11] / unit[:, 0, None]).astype("f").astype(float)
    kset = (1, 3, 12, 72, 288) if rich else (12, 72, 288)
    cols = [np.log(0.1 + np.sqrt((v[:, -k:] ** 2).mean(1) * 12)) for k in kset]
    if rich:
        n = (b[:, :, 4] / unit[:, 2, None]).astype("f").astype(float)
        cols.extend(np.log(0.1 + n[:, -k:].mean(1)) for k in kset)
        hour = b[:, -12:]
        q = hour[:, :, 5] / unit[:, 1, None]
        rv = np.linalg.norm(hour[:, :, 11], axis=1) / unit[:, 0]
        cols.extend(
            [
                np.log(0.1 + q.mean(1)),
                np.arcsinh(hour[:, :, 0].sum(1) / unit[:, 0] / (rv + 0.1)),
                hour[:, :, 12].max(1) / unit[:, 0] / (0.1 + rv),
                hour[:, :, 14].mean(1) / 20,
                hour[:, :, 15].mean(1) / 20,
                (q * hour[:, :, 6]).sum(1) / q.sum(1).clip(1.0e-5),
            ]
        )
    return np.column_stack(cols).astype("f")


def indices(lex, b, unit, num):
    """Extract the most recent three words in a single batch with the stored dictionary."""
    span = 12 - LAGS[-num]
    pos = np.asarray(LAGS[-num:]) - 1
    # Normalize before stacking. Each selected X looks back at most 12 bars and
    # every such bar belongs to its own market even at a concatenation boundary.
    joint = b[:, -span:].copy()
    joint[:, :, [0, 1, 3, 11, 12, 13]] /= unit[:, 0, None, None]
    joint[:, :, 5] /= unit[:, 1, None]
    joint[:, :, 4] /= unit[:, 2, None]
    x = raw_features(joint.reshape(-1, b.shape[-1]), np.ones(3))[0]
    x = x.reshape(len(b), span, -1)[:, pos].reshape(len(b) * num, -1)
    d = lex.d
    standardized = ((x - d["xmean"]) / d["xsd"]).clip(-5, 5)
    z = ((project(standardized, d) - d["center"]) * d["factor"]).astype("f")
    return assign(z, d["book"]).reshape(len(b), num)


def issue(reader, b, t, unit, name):
    if name == "logit":
        return logit(reader.logits[name], state(b, unit, False))
    z = np.column_stack([state(b, unit, True), clock(t)])
    if "+" in name:
        ids = indices(reader.lex, b, unit, int(name[-1]))
        z = np.column_stack([z, ids]).astype("f")
    return reader.trees[name].predict(z, num_threads=1)


def run():
    month = "2025-08"
    reader = trained("client", month)
    tapes = [year("client", month, a, False) for a in CLIENTS]
    markets = [(r, np.arange(371, 371 + 12 * 24, 12)) for r in tapes]
    ref = reader.predict_many(markets)
    cases = []
    for i in markets[0][1]:
        cases.append(
            (
                np.stack([r[0][i - 287 : i + 1] for r in tapes]),
                np.array([r[1][i] for r in tapes]),
                np.stack([r[2] for r in tapes]),
            )
        )
    names = ["logit", "tree", "tree+w1", "tree+w3"]
    timings = {k: [] for k in names}
    diff = {}
    for name in names:
        expected = ref[name].reshape(len(tapes), -1).T
        actual = np.array([issue(reader, *c, name) for c in cases])
        diff[name] = float(np.max(np.abs(expected - actual)))
    cpuinfo = Path("/proc/cpuinfo")
    cpu = "unknown"
    if cpuinfo.is_file():
        cpu = next(
            (
                x.partition(":")[2].strip()
                for x in cpuinfo.read_text().splitlines()
                if x.startswith("model name")
            ),
            cpu,
        )
    for j in range(25):
        for i, c in enumerate(cases):
            for k in np.roll(names, (i + j) % len(names)):
                start = time.perf_counter_ns()
                issue(reader, *c, k)
                timings[k].append((time.perf_counter_ns() - start) / 1e6)
    return dict(
        cpu=cpu,
        n_markets=len(tapes),
        hours=len(cases),
        n_calls=len(timings["logit"]),
        max_delta=diff,
        ms={
            k: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)))
            for k, v in timings.items()
        },
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        r = run()
    print(r)
    (HERE / "latency.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n")
