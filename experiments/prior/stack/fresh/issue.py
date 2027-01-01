"""Issue from archived inputs only. Generate all arms before computing outcomes."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[4]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from prior.stack.fresh.inference import SEEDS, LENGTH, history, predict, readers
from prior.stack.fresh.fit import HERE, WORK, ROOT, SOURCE, coefficients, linear
from cohort import panel
from engine.market import GATE, save
from context.levels import hourly_y
import numpy as np

RECORDS = ROOT / "experiments/meaning/revision/records"


def inputs(group):
    index = json.loads((RECORDS / (group + ".json")).read_text())
    coverage = json.loads((RECORDS / (group + "-coverage.json")).read_text())
    names, periods = index["assets"], list(panel.periods(SOURCE[group]))
    all_months = [str(np.datetime64(index["epoch"], "M") + k) for k in range(16)]
    assert len(names) == 16 and set(coverage) == set(names) and periods == all_months[4:]
    hours = {}
    for s in names:
        rows = coverage[s]
        assert rows and (len(rows) == 16 or rows[-1]["reason"] != "complete")
        for i, report in enumerate(rows):
            m = report["month"]
            assert report["market"] == s and m == all_months[i]
            assert i == len(rows)-1 or report["reason"] == "complete"
            assert report["start"] == panel.date(m)
            if m in periods:
                hours[s, m] = max(0, 1 + (report["finish"] - report["start"] - 3900)//3600)
    return names, periods, hours


def provenance(group, m):
    """Pin the monthly networks, dictionaries, and source-only calibration fit."""
    home = panel.home(SOURCE[group])
    folder = home / "walk" / m / "sequence"
    files = [folder / "lexicon.npz", home / "combination" / m / "ratio.npz"]
    for seed in SEEDS:
        files.extend([folder / f"raw-{seed}.pt", folder / f"base-{seed}.pt",
                      home / "same_price" / m / f"ratio-{seed}.pt"])
    digest = hashlib.sha256()
    for p in files:
        digest.update(p.read_bytes())
    return digest.hexdigest()


def one(item, models, lex, specs, fitted):
    tape, ix, t = item
    b, times, u = tape
    assert np.array_equal(times[ix+13], t+3900)
    cutoff = ix[-1] + 1
    past = b[:cutoff], times[:cutoff], u
    d = linear(past, ix, lex, specs, fitted)
    z = history(past, ix, lex, specs)
    assert np.array_equal(z["ids"][LENGTH-1::12, 3].numpy(), d["id_last"])
    assert np.array_equal(z["stale"][LENGTH-1::12].numpy(), d["id_ratio"])
    for arm, nets in models.items():
        d["p__"+arm] = predict(nets, z, batch=8)
    previous = np.linalg.norm(b[ix[:, None]+np.arange(-11, 1), 11], axis=1)/(GATE*u[0])
    target = hourly_y((b[:, 11]/u[0]).astype("f")[:, None], ix)
    return dict(t=t.astype("u4"), previous=previous.astype("f"), y=target.astype("f"), **d)


def generate(group, m, names, hours):
    source = SOURCE[group]
    saved = WORK / (group + "-" + m + ".npz")
    if saved.is_file():
        return
    lex, specs = panel.lexicon(source, m), panel.specs(source, m)
    models, fitted = dict(readers(source, m, lex, specs)), coefficients(m)
    chunks = []
    for j, s in enumerate(names):
        n = hours.get((s, m), 0)
        if not n:
            continue
        item = panel.retrieve("revision-"+group, s, m)
        assert len(item[1]) == n
        data = one(item, models, lex, specs, fitted)
        chunks.append(dict(asset=np.full(n, j, dtype="u1"), **data))
    if not chunks:
        raise ValueError("No observed hours for " + m)
    rows = {k:np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
    order = np.lexsort((rows["asset"], rows["t"]))
    save(saved, **{k:v[order] for k, v in rows.items()})


def run(group):
    names, periods, hours = inputs(group)
    parts = []
    for m in periods:
        start = time.monotonic()
        generate(group, m, names, hours)
        with np.load(WORK / (group + "-" + m + ".npz")) as f:
            part = dict(f)
        expected = [hours.get((s,m), 0) for s in names]
        assert np.array_equal(np.bincount(part["asset"], minlength=len(names)), expected)
        print(group, m, len(part["t"]), "hours", round(time.monotonic()-start, 2), "s",
              round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024), "MiB", flush=True)
        parts.append(part)
    save(HERE / (group+".npz"), assets=names, months=periods,
         model_hashes=[provenance(group, m) for m in periods],
         **{k:np.concatenate([d[k] for d in parts]) for k in parts[0]})


def old(source):
    """An already scored symbol, for timing and an independent alignment check."""
    m = panel.periods(source)[0]
    lex, specs = panel.lexicon(source, m), panel.specs(source, m)
    name = panel.test_names(source)[0]
    start = time.monotonic()
    models = dict(readers(source, m, lex, specs))
    result = one(panel.retrieve(source, name, m), models, lex, specs, coefficients(m))
    print(source, m, name, len(result["t"]), round(time.monotonic()-start,2), "s",
          round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024), "MiB")
    with np.load(HERE.parent / "next" / (source+".npz")) as ref:
        ix = np.flatnonzero(ref["asset"] == 0)[:len(result["t"])]
        assert np.array_equal(ref["t"][ix], result["t"])
        assert np.array_equal(ref["event"][ix], result["y"] > 1)
        for k in ("har", "logit", "last", "shape", "ratio"):
            print(k, "max absolute delta", abs(result[k] - ref[k][ix]).max())
            np.testing.assert_allclose(result[k], ref[k][ix], atol=1.e-10)
    with np.load(ROOT / "experiments/meaning/challenge" / (source+".npz")) as ref:
        assert np.array_equal(ref["C"][ix], result["id_hand"])
    for key in ("p__raw", "p__base", "p__ratio"):
        fn = "same" if key == "p__ratio" else "v1"
        with np.load(panel.store(source) / m / (fn+".npz")) as ref:
            print(key, "max absolute delta", abs(result[key]-ref[key][:,0]).max())
            np.testing.assert_allclose(result[key], ref[key][:,0], atol=1.e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=SOURCE)
    parser.add_argument("--old", action="store_true", help="only run one previously studied symbol")
    arg = parser.parse_args()
    old(SOURCE[arg.group]) if arg.old else run(arg.group)
