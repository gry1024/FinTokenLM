"""Rebuild the source counts from August through November, without reading December."""
from pathlib import Path
import os
import sys
import json
import hashlib
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
import numpy as np
from engine.fields import series
from engine.market import utc, SOURCE, NEW, HOME
from language.lexicon import Lexicon
from language.tape import prepare, labels
from meaning.revision.learn import targets
from meaning.clock.portable.verify import original, reference


def encode(b, t, unit, j, lex):
    x, k, state, _ = prepare(b, t, unit)
    w = lex.encode(x[j], k[j])[3]
    ix = j[:,None] + np.arange(-11, 1)
    moves = b[ix, 15].sum(1)
    n = b[ix, 4] / unit[2]
    speed = (n[:, -3:].mean(1) + .2) / (n.mean(1) + .2)
    c = 4 * np.searchsorted([1, 4, 12, 30, 60, 120, 180], moves, side="right")
    c += np.searchsorted([.5, .9, 1.5], speed, side="right")
    y, names, _ = labels(state, j)
    return np.stack([w, c]), y, names


def minute_check(symbol, b, t, ix, events):
    """Confirm each top-of-hour label boundary using archived one-minute closes."""
    pieces = []
    for m in ("2026-09", "2026-10", "2026-11"):
        with ZipFile(HOME / f"{symbol}USDT-1m-{m}.zip") as z, z.open(z.namelist()[0]) as f:
            pieces.append(np.loadtxt(f, delimiter=",", usecols=(0,4,8)))
    minute = np.concatenate(pieces)
    end = minute[:, 0] // 1000000 + 60
    loc = np.searchsorted(end, t[ix])
    np.testing.assert_array_equal(end[loc], t[ix])
    np.testing.assert_array_equal(end[loc + 5], t[ix]+300)
    p0, pt = minute[loc, 1], minute[loc+5, 1]
    np.testing.assert_array_equal(events[:, 14], pt > p0)
    trades = minute[loc[:,None] + np.arange(-59,6), 2]
    np.testing.assert_array_equal(trades.reshape(len(ix),13,5).sum(2), b[ix[:,None]+np.arange(-11,2), 4])
    return p0 == pt


def counts():
    begin, end = utc("2026-10-01"), utc("2026-12-01")
    lex = Lexicon()
    units = json.loads((ROOT / "src/models/units.json").read_text())
    all_rows = np.zeros((2, 32, 67), "i4")
    top = np.zeros((2, 32, 23), "i4")
    legacy = np.zeros_like(top)
    edits = np.zeros(22, "i4")
    for s in SOURCE:
        b, t, unit = series(s)
        assert t[-1] == end and t[0] == utc("2026-08-01") + 300
        np.testing.assert_array_equal(unit, units[s])
        j = np.flatnonzero((t >= begin) & (t + 3900 <= end))
        code, y, names = encode(b, t, unit, j, lex)
        select = t[j] % 3600 == 0
        exact = targets(b, unit, j[select])[:, :22]
        ties = minute_check(s, b, t, j[select], exact)
        assert np.all(ties[exact[:,14] != y[select,14]])
        edits += (y[select, :22] != exact).sum(0).astype("i4")
        for arm, ids in enumerate(code):
            hot = np.eye(32)[ids]
            all_rows[arm] += (hot.T @ np.column_stack([np.ones(len(y)), y])).astype("i4")
            top[arm] += (hot[select].T @ np.column_stack([np.ones(len(exact)), exact])).astype("i4")
            legacy[arm] += (hot[select].T @ np.column_stack([np.ones(len(exact)), y[select, :22]])).astype("i4")
    for a, arm in enumerate(("W", "C")):
        np.testing.assert_array_equal(original(all_rows[a]), reference(arm))
    np.testing.assert_array_equal(top[0].sum(0), top[1].sum(0))
    np.savez_compressed(HERE / "counts.npz", all_rows=all_rows, hour=top, legacy=legacy, edited=edits)
    files = ("src/language/weights/lexicon.npz", "src/models/units.json", "experiments/meaning/W.u16", "experiments/meaning/wire/C.u16")
    version = {k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in files}
    spec = dict(version="2026-09-UTC00-5m", arms=["W","C"], assets=NEW, columns=names[:22],
                rows=32, dtype="<u2", divisor=10000, epoch="UTC unix seconds", prior=256,
                forecast_seconds=[0,300], source=SOURCE, training=[begin,end], source_minimum_future_seconds=3900,
                inputs_sha256=version)
    (HERE / "spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print("source rows", all_rows[0,:,0].sum(), "on the hour", top[0,:,0].sum(), "edits", edits.tolist())


if __name__ == "__main__":
    counts()
