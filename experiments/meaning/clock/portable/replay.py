"""Replay the previously examined December archive. No fitting or live records."""
from pathlib import Path
import argparse
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[3]) / _sub)) if (Path(HERE.parents[3]) / _sub).is_dir() else None
from meaning.clock.read import WEIGHT, Calendar, write
from meaning.clock.portable.receiver import decode10, overlay, SPEC
from meaning.clock.portable.verify import check, reference, update
from meaning.ties.score import apply
import numpy as np


def run(save=False):
    check()
    with np.load(HERE.parents[1] / "data/december.npz") as f:
        w, t, asset = f["codes"][:, 3], f["t"].astype("i8"), f["asset"]
        labels = np.unpackbits(f["labels"], count=66, axis=1)
    y = apply("blind", t, asset, labels, "also_double")[:, :22]
    with np.load(HERE.parents[1] / "challenge/december.npz") as f:
        c = f["C"]
    with np.load(HERE / "counts.npz") as f:
        legacy = f["legacy"]
    meta = dict(hours=len(np.unique(t)), assets=SPEC["assets"])
    clock = Calendar(meta, dict(t=t, asset=asset, previous=np.zeros(len(t))), 168)
    errors = {}
    examples = []
    for k, (arm, ids) in enumerate((("W", w), ("C", c))):
        prior = reference(arm)
        new = np.fromfile(HERE / (arm + ".u16"), "<u2").reshape(32, 22)
        p0 = prior[:, :22]
        merged = overlay(arm, prior.tobytes(), int(t[0]))
        expected = np.column_stack([new, prior[:,22:]])
        np.testing.assert_array_equal(np.frombuffer(merged, "<u2").reshape(32, 66), expected)
        for name, table in (("all", p0), ("legacy", update(prior, legacy[k])), ("hour", new)):
            errors[arm+"."+name] = ((table[ids] / 10000. - y)**2) @ WEIGHT
        # Receiver interoperability on every batch. Write only the first example.
        for lo in range(0, len(w), 16):
            rows = slice(lo, lo+16)
            np.testing.assert_array_equal(asset[rows], np.arange(16))
            assert np.all(t[rows] == t[lo])
            packet = np.packbits(np.unpackbits(ids[rows,None], axis=1)[:, -5:]).tobytes()
            received = decode10(arm, packet, int(t[lo]))
            result = np.array([list(x["p"].values()) for x in received.values()])
            np.testing.assert_array_equal(result, new[ids[rows]] / 10000.)
            if lo == 0:
                i = int(ids[0])
                examples.append(dict(arm=arm, origin=t[0], utc=str(t[0].astype("datetime64[s]")),
                     payload=packet.hex(), market=meta["assets"][0], code=i, event=SPEC["columns"][4],
                     old=p0[i,4]/10000., updated=new[i,4]/10000., actual=y[0,4]))
    rows = []
    for pair in ("W.all/C.all", "W.hour/C.hour", "W.hour/W.all", "C.hour/C.all",
                 "W.hour/W.legacy", "C.hour/C.legacy"):
        left, right = pair.split("/")
        summary = clock.paired(errors[left], errors[right])
        bounds = summary["blocks"]["168"]["percent"]
        rows.append(dict(pair=pair, rows=len(t), hours=meta["hours"], left=summary["model"],
                         right=summary["reference"], drop_pct=summary["percent"], lo=bounds[0], hi=bounds[1]))
        print(pair, round(summary["percent"],5), np.round(bounds,5))
    if save:
        write(HERE / "example.csv", examples)
        write(HERE / "december.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--save", action="store_true")
    run(cli.parse_args().save)
