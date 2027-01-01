"""Decompose the two fixed alert cutoffs. No search or fitting. Intervals are descriptive."""

import json
import numpy as np
from transfer import PERIODS, CACHE, OUTPUT, NAMES, calculate, fingerprint, LOCK
from report import draws, save


def evaluate():
    if fingerprint() != json.loads(LOCK.read_text()):
        raise RuntimeError("locked inputs changed")
    pieces = []
    for m in PERIODS:
        piece = calculate(CACHE / "transfer", m)
        pieces.append(piece)
    rows = {k: np.concatenate([r[k] for r in pieces]) for k in ("t", "y", "local", "cross")}
    y = rows["y"]
    valid = np.isfinite(y)
    count = valid.sum(1)
    n = int(count.sum())
    summary = []
    packet = {
        "t": rows["t"],
        "n": count,
        "columns": np.array(["hits_added", "hits_lost", "fp_added", "fp_removed"]),
    }
    for role in ("cross", "local"):
        with np.load(OUTPUT / "paired.npz") as original:
            np.testing.assert_array_equal(rows["t"], original["t"])
            np.testing.assert_array_equal(count, original["n"])
            np.testing.assert_allclose(
                original[role],
                np.nansum(np.square(y[:, :, None] - rows[role]), axis=1),
                atol=1e-12,
                rtol=0,
            )
        for cut in (10, 20):
            alarms = rows[role] >= cut / 100
            j = alarms[:, :, NAMES.index("J32")]
            for key in ("none", "D5", "W", "Grid"):
                a = alarms[:, :, NAMES.index(key)]
                increments = np.column_stack(
                    [(u & ~v & (y == ev)).sum(1) for ev in (1, 0) for u, v in ((j, a), (a, j))]
                )
                packet[f"{role}_{cut}_{key}"] = increments.astype("u1")
                gains = increments[:, ::2] - increments[:, 1::2]
                simulated = draws(rows["t"], count, gains) * n
                l, u = np.quantile(simulated, [0.025, 0.975], axis=0)
                th, tf = gains.sum(0)
                record = dict(
                    role=role,
                    threshold=cut,
                    control=key,
                    **dict(zip(packet["columns"], increments.sum(0))),
                    hits=th,
                    hit_low=l[0],
                    hit_high=u[0],
                    fp=tf,
                    fp_low=l[1],
                    fp_high=u[1],
                )
                summary.append(record)
    save(OUTPUT / "changes.csv", summary)
    np.savez_compressed(OUTPUT / "changes.npz", **packet)


if __name__ == "__main__":
    evaluate()
