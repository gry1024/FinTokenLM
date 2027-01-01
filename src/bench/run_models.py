"""Sequential reproduction of sequence comparisons on a single local device.
The child scripts cache completed folds, arms and seeds. A failed subprocess
leaves earlier outputs in place; invoking the same stage resumes that stage.
"""

from __future__ import annotations
import os, sys, subprocess, time, argparse, shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANDIDATES = "base word delta path rich raw x+order x+U x+path path_soft order_soft raw_word soft shape candle x+order_soft x+delta raw_soft raw_shape x+rich U delta_soft rich_soft"
COMMON = "word base raw candle raw_word soft shape path delta x+U x+order"
STAGES = {
    "recovery-v1": ["experiments/recovery/forecast.py v1 --device cuda"],
    "recovery-fit": ["experiments/recovery/train.py --device cuda"],
    "recovery-compare": ["experiments/recovery/forecast.py gru --device cuda"],
    "opinion": ["experiments/opinion/train.py --device cuda"],
    "cohort-direct": ["src/cohort/forecast.py cohort v1 same --device cuda"],
    "eq-main": ["src/development/equal.py client train --device cuda", "src/development/equal.py client test --device cuda", "src/development/equal.py cohort test --device cuda"],
    "eq-early": ["src/development/equal.py early train --device cuda", "src/development/equal.py early test --device cuda"],
    "equal-rate": ["src/study/comparison_train.py --device cuda"],
    "condition": ["src/development/residual.py client --device cuda"],
    "lab-history": ["src/cohort/forecast.py client future --device cuda"],
    "early-lex": ["src/cohort/panel.py early lex --device cuda"],
    "early-sequence": ["src/cohort/panel.py early word --device cuda"],
    "early-same": ["src/cohort/panel.py early same --device cuda"],
    "early-condition": ["src/development/residual.py early --device cuda"],
    "cohort-sequence": ["src/cohort/forecast.py cohort v1 same ar future --device cuda"],
    "early-test": ["src/cohort/forecast.py early v1 same ar future --device cuda"],
    "annual-train": ["src/study/calendar_training.py --device cuda"],
    "annual-score": ["src/study/calendar_score.py --device cuda"],
    "main-test": [
        "src/study/sequence.py --season blind --device cuda",
        "src/language/generate.py word base --draws 128 --period 3600 --batch 64 --seeds 47 131 509 --season blind",
        "src/study/generative.py --season blind",
    ],
    "annual-paths": ["src/study/calendar_ar.py --roles client"],
    "annual-sensitivity": ["src/study/calendar_ar.py --roles sender"],
    "innovate-dev": ["src/innovation/fit.py " + CANDIDATES, "src/study/innovation_score.py " + CANDIDATES],
    "innovate-test": [
        "src/innovation/fit.py " + CANDIDATES + " --season fit",
        "src/study/innovation_score.py " + CANDIDATES + " --season blind --device cuda",
    ],
    "common-dev": [
        "src/innovation/conditional.py " + COMMON + " --draws 128",
        "src/study/innovation_score.py " + COMMON + " --conditional --draws 128",
    ],
    "common-test": [
        "src/innovation/conditional.py " + COMMON + " --season fit",
        "src/innovation/conditional.py " + COMMON + " --season blind --draws 128",
        "src/study/innovation_score.py " + COMMON + " --conditional --draws 128 --season blind",
    ],
    "no-hour": [
        "src/language/fit.py word base --aux 0",
        "src/language/generate.py word base --aux 0 --seeds 47 131 509 --draws 128 --period 3600 --batch 64",
        "src/study/generative.py --aux 0",
    ],
}


def run(stages, device, log, attempts):
    for key in stages:
        file = log / f"{key}.txt"
        for command in STAGES[key]:
            argv = shlex.split(command.replace("--device cuda", "--device " + device))
            start = time.perf_counter()
            env = dict(os.environ)
            if device == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
            print("start", key, command, flush=True)
            for i in range(attempts):
                with file.open("ab", buffering=0) as stream:
                    status = subprocess.run(
                        [sys.executable, "-Bu", *argv], cwd=ROOT, env=env, stdout=stream, stderr=stream
                    )
                if not status.returncode:
                    break
                last = file.read_bytes()[-1200:]
                print("failed", key, "attempt", i + 1, file, flush=True)
                if b"CUDA error:" not in last or i + 1 == attempts:
                    status.check_returncode()
            print("completed", key, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stages", choices=STAGES, nargs="+")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--log", type=Path, default=Path.home() / ".cache/quantllm/field/log")
    p.add_argument("--attempts", type=int, default=2)
    a = p.parse_args()
    a.log.mkdir(parents=True, exist_ok=True)
    run(a.stages, a.device, a.log, a.attempts)
