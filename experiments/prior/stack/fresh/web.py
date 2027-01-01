"""File-compatible column records for the offline stack comparison and decision ledger."""

import base64
import gzip
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[4]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from prior.stack.fresh import read
import numpy as np

SCALE = 10000


def pack(x):
    """Same wire format as proof.build.pack without its training imports."""
    a = np.asarray(x).astype(x.dtype.newbyteorder("<"), copy=False)
    raw = gzip.compress(a.tobytes(), compresslevel=6, mtime=0)
    return dict(dtype=a.dtype.name, bytes=base64.b64encode(raw).decode("ascii"))


def truncate(p):
    cents = np.floor(p*SCALE).astype("u2")
    # Check every possible whole-percent decision, including exact ties.
    assert np.all(p >= 0.) and np.all(p <= 1.)
    assert np.array_equal(cents // 100, np.searchsorted(np.arange(101)/100, p, side="right")-1)
    return cents


def build(group):
    meta, z, raw = read.panel(group)
    local = read.calibrated(meta, z, raw)
    out, weights, _ = read.combine(group, z, local)
    target = z["y"] > 1
    fields = dict(t=z["t"], asset=z["asset"], event=target.astype("u1"),
                  high=(z["previous"] > 1).astype("u1"), previous=z["previous"], y=z["y"],
                  w=z["id_last"], s=z["id_shape"], r=z["id_ratio"], c=z["id_hand"])
    models, pairs = [], []
    for k, p in dict(out, X=local["X"]).items():
        fields["p__"+k] = truncate(p)
        alarm = p >= .2
        w = weights.get(k, {"X":1.})
        models.append(dict(group=group, model=k, n=len(p), observed=target.mean(), mean_p=p.mean(),
                           brier=np.square(p-target).mean(), checks=int(alarm.sum()),
                           hits=int((alarm & target).sum()), false=int((alarm & ~target).sum()),
                           **{j:w.get(j, 0.) for j in read.NAMES}))
    clock = read.Calendar(meta, z, 168)
    for a, b in (*read.MAIN, *read.EXTRA):
        stats = read.compare(clock, target, out[a], out[b])
        pairs.append(dict(group=group, candidate=a, reference=b, main=(a,b) in read.MAIN, **stats))
    return dict(group=group, **meta, scale=SCALE, columns={k:pack(v) for k,v in fields.items()},
                stats=dict(models=models, pairs=pairs, events=int(target.sum()), scale=SCALE))


def run():
    tables = [build(group) for group in read.GROUPS]
    adjusted = read.adjust([r for table in tables for r in table["stats"]["pairs"]])
    for table in tables:
        table["stats"]["adjusted"] = adjusted
        group = table["group"]
        body = json.dumps(table, separators=(",", ":"), allow_nan=False, default=lambda x:x.item())
        file = read.HERE / f"web-{group}.js"
        file.write_text(f'globalThis.QData["stack/{group}"]={body};\n', encoding="utf8")
        print(file.name, table["n"], "rows", len(table["columns"]), "columns", file.stat().st_size, "B")


if __name__ == "__main__":
    run()
