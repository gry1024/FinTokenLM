"""Post-screen sensitivity to map precision. Keep original model, states and probabilities."""

import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from rate.data import ROOT, load, paths, periods
from rate.decision import FIXED, GROUPS, read
from rate.evaluate import decode, mapping, pack, score, send, unpack, write
from rate.replay import delivery


def roundtrip(params, bits):
    payload = {k: v.astype("<f" + str(bits // 8)) for k, v in params.items()}
    return len(mapping(payload)), {k: v.astype(float) for k, v in payload.items()}


def simulate(folder, x, name, bits):
    """Round once in the published files; all local computations stay in float64."""
    info, blob, enc, dec = delivery(folder, name)
    parts = [roundtrip(obj, bits) for obj in (enc, *dec)]
    size = [e[0] for e in parts]
    r, c, b = [int(info[k]) for k in ("r", "c", "bits")]
    count = x["valid"].sum(1)
    old = unpack(blob, b, count)
    encoded = send(x, name, r, c, parts[0][1])
    packet = pack(encoded, b, count)
    word = unpack(packet, b, count)
    p = decode(x["side"], name, r, c, word, [received for _, received in parts[1:]])
    if bits == 64 and (packet != blob or sum(size) + len(blob) != int(info["shared"])):
        raise ArithmeticError("reference bytes changed")
    changed = word != old
    if changed.ndim == 2:
        changed = changed.any(1)
    y = decode(x["side"], name, r, c, old, dec)
    metrics, cal = score(p, x["y"], x["valid"], y)
    return (
        np.asarray([len(p), len(count), len(packet), *size, changed.sum(), np.abs(p - y).sum()]),
        metrics.sum(0),
        cal,
    )


def analyze(group):
    base = {r["name"]: r for r in read(group, "scores")}
    null = np.array([float(base["none"][a + "_brier"]) for a in ("risk", "speed")])
    rows = {}
    for m in periods(group):
        _, folder = paths(group, m)
        x = load(folder / "evaluation.npz")
        for name in (*FIXED, "C", "H"):
            for bits in (64, 32, 16):
                summary = simulate(folder, x, name, bits)
                k = (name, bits)
                rows[k] = summary if k not in rows else [x + y for x, y in zip(rows[k], summary)]
    for (name, bits), (info, measures, cal) in rows.items():
        n, frames, wire, enc, r0, r1, changed, err = info
        brier = measures[:, 0] / n
        skill = 100 * (1 - brier / null)
        ece = np.abs(cal[:, :, 1] - cal[:, :, 2]).sum(1) / n
        hits = measures[:, 3] / frames
        if bits == 64 and not np.isclose(
            skill.mean(), float(base[name]["mean"]), atol=1e-8, rtol=0
        ):
            raise ArithmeticError("reference prediction changed")
        yield {
            "group": group,
            "name": name,
            "map_precision": bits,
            "rows": int(n),
            "wire": int(wire),
            "encoder": int(enc),
            "reader0": int(r0),
            "reader1": int(r1),
            "publication_month": (enc + r0 + r1) / 12,
            "shared_per_row": (wire + enc + r0 + r1) / n,
            "changed": int(changed),
            "changed_fraction": changed / n,
            "prediction_mae": err / (2 * n),
            "risk": skill[0],
            "speed": skill[1],
            "mean": skill.mean(),
            "risk_ece": ece[0],
            "speed_ece": ece[1],
            "risk_top3": hits[0],
            "speed_top3": hits[1],
        }


def summary(rows, hours=720):
    for group in GROUPS:
        for bits in (64, 32, 16):
            t = {r["name"]: r for r in rows if r["map_precision"] == bits and r["group"] == group}
            p, f = t["P5"], t["F44"]
            diff = p["publication_month"] - f["publication_month"]
            # One fixed-size monthly publication, and byte-padded frames.
            minimum = next(m for m in range(1, 1000) if hours * ((m * 3) // 8) > diff)
            yield {
                "group": group,
                "map_precision": bits,
                "hours": hours,
                "p5_monthly": p["publication_month"],
                "f44_monthly": f["publication_month"],
                "minimum_assets_P5_cheaper": minimum,
            }


if __name__ == "__main__":
    with threadpool_limits(1):
        rows = [r for group in GROUPS for r in analyze(group)]
        write(ROOT / "precision.csv", rows)
        write(ROOT / "breakeven.csv", list(summary(rows)))
