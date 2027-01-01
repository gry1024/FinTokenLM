"""Replay an older calendar with the same growers and readers as the original year.

The earlier period gets its own QL_DATA subtree so that a training script can
never open another study's monthly weights by accident. No scheduled jobs.
"""

from __future__ import annotations
import os
import sys
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from prior.obtain import EVAL, HOME, names


def subtask(job, m, device):
    import torch
    from threadpoolctl import threadpool_limits
    import cohort.observations as source
    from transfer.forecast import roster_for
    from cohort.forecast import run
    from cohort.panel import test_names
    from opinion.train import learn, predict

    group = "transfer" if job == "transfer-repeat" else "prior"
    source.test_names = (
        roster_for if group == "transfer" else lambda g: names() if g == "prior" else test_names(g)
    )
    torch.set_num_threads(2)
    with threadpool_limits(2):
        if job == "repeat":
            learn(group, m, device, ["repeat"])
        elif job == "repeat-test" or job == "transfer-repeat":
            predict(group, m, device, ["repeat"])
        elif job in ("context", "v1", "same"):
            run(group, m, device, job)
        else:
            raise ValueError(job)


def main(a):
    env = os.environ.copy()
    directory = HOME / "run"
    inner = directory / "field"
    if a.stage != "transfer-repeat":
        p = inner / "prior"
        p.mkdir(parents=True, exist_ok=True)
        for k in ("blocks", "forecasts"):
            name = HOME / k
            name.mkdir(exist_ok=True, parents=True)
            if not (p / k).exists():
                (p / k).symlink_to(name, target_is_directory=True)
        env["QL_DATA"] = str(directory)
    months = a.months or EVAL
    if a.stage == "transfer-repeat" and not a.months:
        from exp.window import PERIODS

        months = PERIODS
    device = ["--device", a.device]

    def execute(*cmd):
        print("run", *cmd, flush=True)
        for r in range(a.attempts):
            run = subprocess.run([sys.executable, "-Bu", *cmd], env=env, cwd=ROOT)
            if run.returncode == 0:
                return
            if r + 1 == a.attempts:
                run.check_returncode()

    if a.stage == "prepare":
        execute("src/study/calendar_training.py", *months, "--prepare", *device)
        execute("src/context/learn.py", *months)
        execute("src/cohort/fit_extra.py", "table", *months)
    elif a.stage == "fit":
        execute("src/study/calendar_training.py", *months, *device)
        execute("src/cohort/fit_extra.py", "same", *months, *device)
    jobs = {
        "fit": ["repeat"],
        "direct": ["v1", "same", "repeat-test"],
        "context": ["context"],
        "transfer-repeat": ["transfer-repeat"],
    }
    for job in jobs.get(a.stage, ()):
        for m in months:
            execute("experiments/prior/run.py", "part", "--job", job, "--months", m, *device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "fit", "direct", "context", "transfer-repeat", "part"])
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--months", nargs="+")
    p.add_argument("--attempts", type=int, default=1)
    p.add_argument("--job")
    a = p.parse_args()
    if a.stage == "part":
        subtask(a.job, a.months[0], a.device)
    else:
        main(a)
