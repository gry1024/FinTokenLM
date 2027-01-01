"""Prepare the first historical issue without showing any outcome to the receiver."""

from __future__ import annotations
import base64
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[4]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from meaning.attention.decision.settings import archive, CODES, FOLDS, HERE, GATES, TASKS, SEED
import numpy as np
from meaning.attention.decision.read import reader
from meaning.attention.decision.wire import pack, wire_type


def encode(table):
    return base64.b64encode(table.astype("<u2").tobytes()).decode("ascii")


def create():
    d = archive("late")
    when = d["t"][0]
    tick = d["t"] == when
    assert tick.sum() == 16 and np.array_equal(d["asset"][tick], np.arange(16))
    m = d["periods"][0]
    with np.load(FOLDS / (m + ".npz")) as f:
        ids = np.column_stack([d["old"][:16], f["ids"][:16]])
        rank = f["rank"][:16]
        rank = np.stack((rank & 15, rank >> 4), axis=2).reshape(16, -1)
        count = f["n"]
        raw = f["raw"]
        norm = f["scaled"]
        peak = f["peak"][:16]
    header = dict(
        utc=datetime.fromtimestamp(int(when), timezone.utc).isoformat(),
        roster=d["names"],
        columns={t: r.astype(int).tolist() for t, r in zip(TASKS, GATES)},
        packets={},
        tables={},
        sender_seed=SEED,
    )
    for i, key in enumerate(CODES):
        if key not in ("W", "V", "P", "A"):
            continue
        bits = sum(int(w) << (75 - j * 5) for j, w in enumerate(ids[:, i]))
        header["packets"][key] = bits.to_bytes(10, "big").hex()
        header["tables"][key] = encode(reader(count[i], raw[i]))
        header["tables"]["U_" + key] = encode(reader(count[i], norm[i]))
    prior = np.rint(10000 * norm[0].sum(1) / count[0].sum())
    header["tables"]["U0"] = encode(prior)
    for mode in ("L", "Q"):
        payload = pack(mode, rank.tolist(), 16, SEED)
        assert len(payload) == (wire_type(mode, 16)[2] + 7) // 8
        header["packets"][mode] = payload.hex()
    (HERE / "packet.json").write_text(json.dumps(header, ensure_ascii=False, indent=1) + "\n")
    category = np.column_stack((d["magnitude"][:16], peak))
    answers = (d["rel"][:16, :, None] & (category[:, :, None] > np.arange(3))).reshape(16, 9)
    result = {s: row.astype(int).tolist() for s, row in zip(d["names"], answers)}
    (HERE / "answers.json").write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    create()
