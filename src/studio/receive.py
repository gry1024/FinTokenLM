"""Reproduce a local 16-market transmission from a downloaded JSON receipt."""

from __future__ import annotations
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.market import iso
from engine.prospect import dump
from language.lexicon import Lexicon
from meaning.wire.read import WEIGHTS, realized, TABLE, UNIT, ASSETS, decode
from meaning.wire.send import encode, pack
from meaning.cost import fast


def inspect(path, issued=None, packet=None):
    item = json.loads(path.read_bytes())
    if issued:
        first = json.loads(issued.read_bytes())
        for key in ("t", "issued_ms", "local_ms", "codes", "hash", "hex", "past", "source"):
            if item[key] != first[key]:
                raise ValueError(f"{key} changed since issue")
    t = item["t"]
    early = max(item["issued_ms"], item["local_ms"])
    if not item["valid"] or not 0 <= early - 1000 * t < 300000:
        raise ValueError("outside the collection window")
    keys = "t", "assets", "book", "source", "hex", "codes"
    assert item["assets"] == ASSETS
    assert item["hash"] == sha256(dump({k: item[k] for k in keys})).hexdigest()
    assert item["book"] == sha256(TABLE["W"].tobytes()).hexdigest()
    past = np.asarray(item["past"], dtype="d")
    assert (past[:, :, 0] * 15 == np.arange(t - 3900, t, 15)).all()
    lex = Lexicon()
    codes = encode(past, lex)
    data = pack(codes["W"])
    for k, x in codes.items():
        assert np.array_equal(x, item["codes"][k])
    assert data.hex() == item["hex"] and np.array_equal(decode(data), codes["W"])
    if packet is not None:
        assert packet.read_bytes() == data
    print(
        iso(t),
        "UTC",
        data.hex(),
        len(data),
        "bytes",
        round(300 + t - early / 1000, 3),
        "s before target",
    )
    second = fast.word(fast.x_from_cells(past, UNIT), lex.d)
    print("batch implementation", second.hex(), "matches", second == data)
    p = {k: TABLE[k][x].astype(float) / 10000 for k, x in codes.items()}
    p["mean"] = np.tile(TABLE["mean"], (len(ASSETS), 1)) / 10000
    paid = item["status"] == "settled"
    if paid:
        future = np.asarray(item["future"], dtype="d")
        assert item["received_ms"] >= 1000 * (t + 3900)
        assert (future[:, :, 0] * 15 == np.arange(t, t + 3900, 15)).all()
        facts, y = realized(np.concatenate([past, future], axis=1))
        assert np.array_equal(y, item["yes"]) and np.allclose(facts, item["raw"])
    print("symbol  word   forecast(RV rises)    actual ratio")
    for j, s in enumerate(ASSETS):
        result = f"{facts[j, 0]:.4f}" if paid else "pending"
        print(f"{s:<7} W{codes['W'][j]:02} {p['W'][j, 3]:>15.2%}       {result}")
    if paid:
        for k, v in p.items():
            loss = ((v - y) ** 2) @ WEIGHTS
            if not np.allclose(loss, item["scores"][k], atol=1.0e-12):
                raise ValueError(k + " loss mismatch")
            print(k, "22-event Brier", round(float(loss.mean()), 8))
    return data


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("record", type=Path)
    a.add_argument("--issued", type=Path, help="corresponding receipt saved before settlement")
    a.add_argument("--packet", type=Path, help="compare to a ten-byte file")
    args = a.parse_args()
    inspect(args.record, args.issued, args.packet)
