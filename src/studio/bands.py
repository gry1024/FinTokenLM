"""Bring together three disjoint views: historical diagnostics, post-hoc re-reads and signed calls."""

from __future__ import annotations
from pathlib import Path
import sys
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from language.deploy.read import ARMS, compare
from language.reading import freeze, peers
from studio.archive import emit


def earlier():
    study = ROOT / "data/live"
    table, other = freeze.load(), peers.load()
    rounds = []
    for f in sorted((study / "src/language/calls").glob("1?????????.json")):
        info = json.loads(f.read_bytes())
        if not info["valid"]:
            continue
        t = int(f.stem)
        outcome = study / "actual" / f.name
        if not outcome.exists():
            continue
        with np.load(study / "src/language/pred" / (f.stem + ".npz")) as pack:
            rows = freeze.apply(table, pack)
            comparison = peers.apply(other, pack)
        actual = json.loads(outcome.read_bytes())
        for row, peer, name, y in zip(rows, comparison, actual["assets"], actual["rv"]):
            assert row["asset"] == peer["asset"] == name
            row.update(raw=peer["raw"], candle=peer["candle"], y_bp=y)
        r = dict(t=t, delay=info["issued_ms"] - 1000 * t, rows=rows, status="settled")
        r["stats"] = compare([r])
        rounds.append(r)
    return dict(
        arms=ARMS,
        rounds=rounds,
        hours=compare([r for r in rounds if r["t"] % 3600 == 0]),
        all=compare(rounds),
    )


def render():
    read = ROOT / "src/language/reading"
    summary = json.loads((read / "summary.json").read_bytes())
    examples = json.loads((read / "examples.json").read_bytes())
    print("tail", emit("ranked", dict(summary=summary, examples=examples)))
    if (read / "frozen.json").is_file():
        past = earlier()
        print("posthoc", emit("posthoc", past))
        print({k: round(v["score"], 5) for k, v in past["hours"].items()})


if __name__ == "__main__":
    render()
