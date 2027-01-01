"""Choose examples using local word predictions only. Reveal outcomes separately."""

from __future__ import annotations
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[4]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from meaning.attention.summer.setting import HERE, N, MINE, QUESTIONS
from meaning.attention.summer import wire
from meaning.attention.summer.read import load
import numpy as np


def main():
    d, y, ids, tables, _, rank = load()
    eligible = list(range(MINE))
    table = tables["local_W"].astype("<u2")
    chosen = [0]
    for i, words in enumerate(ids["W"]):
        packet = wire.pack_ids(words)
        if set(wire.pick(table, packet, 0, eligible)) != set(wire.pick(table, packet, 2, eligible)):
            if i not in chosen:
                chosen.append(i)
            break
    else:
        raise RuntimeError("No threshold disagreement found")
    # The two extremal choices and the list alternatives come entirely from the packet.
    history = []
    selected = []
    for i in chosen:
        stamp = int(d["stamp"][i])
        words = wire.pack_ids(ids["W"][i])
        scores = rank[i].astype(int).tolist()
        names = {
            m: wire.pack(m, [row[9:] if m == "L" else row[:9] for row in scores])
            for m in wire.LISTS
        }
        history.append(
            dict(hour=i, issue_utc=str(np.datetime64(stamp, "s")) + "Z", local_W=words, **names)
        )
        pos = slice(i * N, (i + 1) * N)
        last = d["previous"][pos].astype("d")
        next_ = d["future"][pos].astype("d")
        offset = d["units"][:, 0] * np.sqrt(12) * 0.1
        selected.append(
            dict(
                previous_bp=last.round(4).tolist(),
                actual_bp=next_.round(4).tolist(),
                ratio=((next_ + offset) / (last + offset)).round(6).tolist(),
                hit=y[i].astype(int).tolist(),
            )
        )
    (HERE / "local_W.u16").write_bytes(table.tobytes())
    meta = dict(markets=d["names"].tolist(), tasks=QUESTIONS, private=MINE, examples=history)
    for name, payload in [("packets", meta), ("settled", selected)]:
        (HERE / (name + ".json")).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n"
        )


if __name__ == "__main__":
    main()
