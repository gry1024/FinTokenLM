"""Use the original recovery readers on the earlier, disjoint historical calendar."""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from prior.obtain import HOME, EVAL, names


def workers(a):
    env = os.environ.copy()
    env["QL_DATA"] = str(HOME / "run")
    for n in range(a.attempts):
        run = subprocess.run(
            [
                sys.executable,
                "-Bu",
                __file__,
                a.task,
                "--inner",
                "--device",
                a.device,
                "--months",
                *a.months,
            ],
            env=env,
            cwd=ROOT,
        )
        if run.returncode == 0:
            return
        if n == a.attempts - 1:
            run.check_returncode()


def run(a):
    import torch
    from threadpoolctl import threadpool_limits
    from recovery.forecast import predict
    from recovery.train import train, ARMS
    import cohort.observations as panel
    from recovery import score

    torch.set_num_threads(2)
    if a.device == "cuda" and a.task == "fit":
        torch.set_float32_matmul_precision("high")
    panel.test_names = lambda _: names()
    periods = lambda _: EVAL
    with threadpool_limits(2):
        if a.task == "score":
            # The web exporter imports proof.build, whose CPU-only mode hides CUDA.
            from studio import alarms

            score.periods = periods
            score.score("prior", False)
            alarms.periods = periods
            alarms.build("prior")
            return
        for m in a.months:
            if a.task == "fit":
                train("prior", m, ARMS, a.device)
            else:
                predict("prior", m, a.device, a.task)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("physical", "fit", "v1", "gru", "both", "score"))
    p.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--attempts", type=int, default=1)
    p.add_argument("--months", nargs="+", default=EVAL)
    a = p.parse_args()
    (run if a.inner else workers)(a)
