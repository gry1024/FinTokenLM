"""Small supplementary datasets for the interactive interventions."""

from pathlib import Path
import json, sys, csv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from studio.archive import emit


def read(p):
    return json.loads((ROOT / p).read_bytes())


def clocks():
    folder = ROOT / "experiments/meaning/clock"

    def records(name):
        with (folder / name).open() as f:
            return list(csv.DictReader(f))

    phase = records("phase.csv")
    metrics = ["rv5_gt1", "n5_gt1", "rv60_gt1", "n60_gt1", "jump5_gt_half"]
    curve = {}
    for metric in metrics:

        def avg(rows):
            return sum(float(v[metric]) for v in rows) / len(rows)

        curve[metric] = [
            avg([v for v in phase if int(v["minute"]) == minute]) for minute in range(0, 60, 5)
        ]
    pairs = [
        r
        for r in records("pairs.csv")
        if r["pair"]
        in ("W.hour/W.all", "W.all/C.all", "W.hour/C.hour", "W.hour/W.shift", "W.hour/W.half")
    ]
    reverse = [r for r in records("reverse.csv") if r["arm"] in ("W", "C")]
    return dict(curve=curve, pairs=pairs, reverse=reverse)


def make():
    timing = read("experiments/meaning/timing/result.json")
    folder = "experiments/meaning/latequery/reuse/"
    with (ROOT / folder / "paired.csv").open() as f:
        checks = list(csv.DictReader(f))
    data = dict(
        timing=timing,
        clock=clocks(),
        grammar=read("experiments/grammar/followup/summary.json"),
        example=(ROOT / "samples/ATOM.qlm").read_bytes().hex(),
        lines=read(folder + "lines.json"),
        crossings=read(folder + "envelope.json"),
        checks=checks,
    )
    if (ROOT / "experiments/alphabet/scores/report.json").exists():
        data["alphabet"] = read("experiments/alphabet/scores/report.json")
        if (ROOT / "experiments/alphabet/summer/report.json").exists():
            data["summer"] = read("experiments/alphabet/summer/report.json")
    print("increment", emit("increment", data))


if __name__ == "__main__":
    make()
