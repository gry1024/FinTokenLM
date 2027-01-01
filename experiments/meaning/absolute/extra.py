"""Post-hoc comparisons after giving both readers the deterministic code G."""
from pathlib import Path
import sys
import argparse
import csv

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from meaning.absolute.read import HERE, GROUPS, FIELDS, EVENTS, Calendar, pair, holm, replay
from meaning.absolute.model import DIM, indices
import numpy as np

MODELS = ("LG", "LG+W", "LG+C", "LG+S", "LGC+W", "LGC+S")
PAIRS = ("LG+W/LG", "LG+W/LG+C", "LG+W/LG+S", "LGC+W/LG+C", "LGC+W/LGC+S")
JOINT = {
    key: np.unique(np.concatenate([FIELDS["L+" + a] for a in key.replace("+", "")[1:]]))
    for key in MODELS
}


def additional():
    keep = np.zeros((DIM + 2, DIM + 2), bool)
    for col in JOINT.values():
        keep[np.ix_(col, col)] = True
    keep[indices()] = False
    return np.where(np.tril(keep))


def build():
    from meaning.absolute.build import training
    out = {}
    for g in GROUPS:
        arrays = []
        with np.load(HERE / (g + ".npz")) as f:
            for m, previous in zip(f["months"], f["stats"]):
                full = training(g, m, full_matrix=True)
                np.testing.assert_array_equal(previous, full[indices()])
                arrays.append(full[additional()])
                print(g, m, flush=True)
        out[g] = np.stack(arrays)
    np.savez_compressed(HERE / "additional.npz", **out)


def compare(save=False):
    output = []
    i, j = additional()
    for g in GROUPS:
        with np.load(HERE / "additional.npz") as data:
            cross = data[g]
        raw, prob = replay(g, JOINT, lambda row: (i, j, cross[row]))
        clock = Calendar(dict(assets=raw["assets"], hours=len(np.unique(raw["t"]))), raw, 168)
        err = {name: (p - raw["labels"]) ** 2 for name, p in prob.items()}
        for key in PAIRS:
            for k, tag in enumerate(("both", *EVENTS)):
                loss = {name: (value[:, k - 1] if k else value.mean(1)) for name, value in err.items()}
                output.append(pair(clock, loss, g, key, tag))
    pairs = [[r for r in output if r["task"] == "both" and r["pair"] == k] for k in PAIRS]
    for rows, adj in zip(pairs, holm([max(r["p"] for r in rows) for rows in pairs])):
        for line in rows:
            line["holm"] = adj
        print(rows[0]["pair"], *(round(r["drop_pct"], 4) for r in rows), round(adj, 6))
    if save:
        with (HERE / "extra.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(output[0]))
            writer.writeheader()
            writer.writerows(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    if args.build:
        build()
    compare(args.save)
