"""One concrete first frame and its local tables. Include labels separately for classroom replay."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from rate.data import ROOT, load, paths, periods
from rate.replay import delivery, replay, words


def first(group="cohort"):
    month = periods(group)[0]
    folder = paths(group, month)[1]
    x = load(folder / "evaluation.npz")
    size = x["valid"].sum(1)
    n = int(size[0])
    _info, message, _, readers = delivery(folder, "P5")
    key = message[: (5 * n + 7) // 8]
    seq = words(key, 5, [n]).tolist()
    fields = {}
    for name in ("P5", "C", "none", "S22", "F44"):
        p = replay(folder, name, x["side"], size)
        fields[name] = p[:n].tolist()
    issue = int(x["t"][0])

    def utc(t):
        return datetime.fromtimestamp(t, UTC).isoformat()

    return {
        "group": group,
        "month": month,
        "issued": utc(issue),
        "begin": utc(issue + 300),
        "end": utc(issue + 3900),
        "assets": x["assets"][x["valid"][0]].tolist(),
        "side": x["side"][:n].tolist(),
        "payload_hex": key.hex(),
        "words": seq,
        "tables": [r["table"].tolist() for r in readers],
        "forecast": fields,
        "truth": x["y"][:n].astype(int).tolist(),
    }


if __name__ == "__main__":
    (ROOT / "frame.json").write_text(json.dumps(first(), separators=(",", ":")))
