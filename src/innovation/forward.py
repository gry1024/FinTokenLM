"""Real-time assessment of the compressed update, outside its training data."""

from pathlib import Path
from argparse import ArgumentParser
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import torch
from engine.runtime import Engine
from engine.market import ROOT, utc
from engine.streamed import Window, run
from innovation.live_model import Reader, ARMS
from innovation.teacher import DEST
from innovation.fit import model_path, SEEDS


def specification():
    files = [
        ROOT / "src/engine" / "streamed.py",
        ROOT / "src/models" / "units.json",
        ROOT / "src/language/weights" / "lexicon.npz",
        DEST / "innovation.npz",
        ROOT / "docs" / "条件变化词前瞻.md",
        ROOT / "docs" / "条件变化词补记.md",
    ]
    for src, keys in (
        ("innovation", "teacher order stream fit live_model forward"),
        ("language", "lexicon model tape dataset stream fit"),
    ):
        files.extend(ROOT / src / (k + ".py") for k in keys.split())
    files.extend(model_path(arm, s, "fit") for arm in ARMS for s in SEEDS)
    return files, dict(variants=list(ARMS), seeds=list(SEEDS))


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--sources", type=Path, nargs="+", default=[ROOT / "data/live", ROOT / "data/pair"])
    a = p.parse_args()
    files, config = specification()
    sessions = [Window(s, "changes", utc(a.start), files, config) for s in a.sources]
    run(sessions, Reader(Engine().units))
