"""Replay the rate experiment, using existing dispatch artifacts as reference."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path(os.getenv("QL_DATA", Path.home() / ".cache/quantllm")) / "field"
RUNS = ("client", "cohort", "early")


def launch(name, *args):
    env = os.environ.copy()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        env[key] = "1"
    env.update(CUDA_VISIBLE_DEVICES="", MALLOC_ARENA_MAX="2")
    subprocess.run([sys.executable, "-B", str(HERE / (name + ".py")), *args], env=env, check=True)


def locked():
    path = BASE / "lab_refs_rate" / "rule.json"
    if not path.exists():
        raise SystemExit("Run client first to obtain the development-only cost selection.")
    frozen = json.loads(path.read_text())
    keys = ("least", "smaller", "wire", "strict")
    if [frozen[k]["name"] for k in keys] != ["S22", "S22", "P4", "F44"]:
        raise SystemExit(
            "The development screen differs from the locked study. Check dispatch versions."
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=(*RUNS, "report", "all"), default="all", nargs="?")
    a = p.parse_args()
    for group in RUNS:
        if a.stage not in (group, "all"):
            continue
        if group != "client":
            locked()
        for name in ("scores.csv", "costs.csv"):
            path = BASE / "dispatch" / group / name
            if not path.exists():
                raise SystemExit(f"Expected {path}. Run dispatch/run.py {group} first.")
        for name in ("data", "source_fit", "evaluate", "study"):
            launch(name, group)
    if a.stage in ("all", "report"):
        locked()
        for name in (
            "decision",
            "diagnostics",
            "precision",
            "tails",
            "mechanism",
            "smoothing",
            "availability",
            "latency",
            "frame",
            "export",
        ):
            launch(name)


if __name__ == "__main__":
    main()
