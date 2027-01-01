"""Run the frozen scoring script on panels without a high-risk stratum."""

import argparse
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from meaning.revision import read
from proof.read import Calendar


class FullPanel(Calendar):
    def __init__(self, meta, data, block):
        # The reusable calendar expects a prior-state column even for unstratified
        # paired comparisons. No previous-state split is defined in this experiment.
        super().__init__(meta, dict(data, previous=np.full(len(data["t"]), np.nan)), block)

    def interaction(self, *args):
        raise ValueError("No prior-risk stratum in this experiment.")


def run(save=False):
    original = read.Calendar
    try:
        read.Calendar = FullPanel
        panels = {k: read.read(k) for k in read.GROUPS}
    finally:
        read.Calendar = original
    joint = read.joint(panels)
    print(json.dumps(joint, indent=1))
    if save:
        read.publish(read.DATA / "report", dict(panels=panels, joint=joint))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    run(parser.parse_args().save)
