"""Fit additional controls without opening any of the new receiver panels.

Called in the earlier QL_DATA root. Input months are located in the training
year directory. This script does not know which assets will be evaluated.
"""

from __future__ import annotations
from pathlib import Path
import sys, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import save
from context.learn import load, vocab, PATH
from context.readout import trainset, fitted, TASKS


def table(period):
    d = trainset(period, vocab(period), load(period))
    for task in TASKS:
        details = {}
        fitted(d, task, details=details)
        save(PATH / period / (task + "-law.npz"), **details)
    print(period, len(d["t"]), "table", flush=True)


if __name__ == "__main__":
    import torch
    from threadpoolctl import threadpool_limits
    from study.comparison_train import run

    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["same", "table"])
    p.add_argument("periods", nargs="+")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    with threadpool_limits(2):
        for m in a.periods:
            if a.kind == "same":
                run(m, "train", a.device)
            else:
                table(m)
