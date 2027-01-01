"""Read the frozen annual models with the new roster. No training step."""
from __future__ import annotations
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import torch
from threadpoolctl import threadpool_limits
import cohort.observations as roster
from cohort.forecast import run
from cohort.panel import periods, test_names
from recovery.forecast import predict
from transfer.obtain import names


def roster_for(group):
    return names() if group == "transfer" else test_names(group)


def main(args):
    # Keep the original frozen panel code intact. Only the roster lookup changes.
    roster.test_names = roster_for
    for task in args.tasks:
        for month in args.months or periods("transfer"):
            if task in ("physical", "v1-path", "gru-path"):
                predict("transfer", month, args.device, task.split("-")[0])
            else:
                run("transfer", month, args.device, task)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="+", choices=("context", "v1", "same", "physical", "v1-path", "gru-path"))
    p.add_argument("--months", nargs="+")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    with threadpool_limits(a.threads):
        main(a)
