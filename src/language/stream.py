"""Causal states, separate timestamps for training origins and realized targets."""

from __future__ import annotations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import hashlib
import numpy as np
from engine.market import utc, SOURCE, NEW
from language.tape import clock, anchor, PATH, rolling
from language.lexicon import DEST, Lexicon
from language.dataset import one, create

LENGTH = 288
WARM = 72
SEASONS = {
    "oct": ("dev", "2026-10-01", "2026-11-01"),
    "nov": ("dev", "2026-11-01", "2026-12-01"),
    "fit": ("dev", "2026-10-01", "2026-12-01"),
    "blind": ("blind", "2026-12-02T01:00", "2026-12-31"),
}


def features(d, lex):
    x, k, z, w, g = lex.encode(d["x"], d["k"])
    code = np.column_stack([d["c"], w, g])
    a = d["a"]
    ac = np.column_stack(
        [anchor(r) for r in (lex.amp[code[:, 0]], a[:, 0].astype("d"), a[:, 1].astype("d"))]
    )
    tape = dict(
        x=x.astype("f2"),
        k=k.astype("f2"),
        z=z.astype("f2"),
        ids=code,
        ac=ac,
        time=d["t"],
        cal=clock(d["t"]),
    )
    return tape


def prepare_market(d, lex):
    tape = features(d, lex)
    a = d["a"].astype("d")

    def lead(x):
        return np.r_[rolling(x, 12)[13:], np.zeros(13)]

    tape["y"] = np.column_stack(
        [np.sqrt(lead(a[:, 0] ** 2).clip(0)), lead(a[:, 2]), lead(a[:, 3]) / 12]
    ).astype("f")
    return tape


def mapping(s):
    family, lo, hi = SEASONS[s]
    return family, SOURCE if family == "dev" else NEW, utc(lo), utc(hi)


def build(family):
    lex = Lexicon()
    create(family)
    dest = cache(family)
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "ready").is_file():
        return
    assets = SOURCE if family == "dev" else NEW
    store = {}
    for j, sym in enumerate(assets):
        d = one(family, sym)
        z = prepare_market(d, lex)
        if j == 0:
            for k, v in z.items():
                store[k] = np.lib.format.open_memmap(
                    dest / (k + ".npy"), mode="w+", dtype=v.dtype, shape=(len(assets), *v.shape)
                )
        for k, v in z.items():
            store[k][j] = v
        if j % 8 == 0:
            print(sym, flush=True)
    for k in store:
        store[k].flush()
    (dest / "ready").write_text(" ".join(assets))


def cache(family):
    key = hashlib.sha256(
        (DEST / "lexicon.npz").read_bytes()
        + Path(__file__).read_bytes().split(b"def cache(")[0]
        + Path(__file__).with_name("tape.py").read_bytes()
    ).hexdigest()[:12]
    return PATH / (family + "-" + key)


def load(season, keys=None):
    family, assets, lo, hi = mapping(season)
    build(family)
    dest = cache(family)
    if keys is None:
        keys = ["x", "k", "z", "ids", "ac", "cal", "time", "y"]
    z = {k: np.load(dest / (k + ".npy"), mmap_mode="r") for k in set(keys) | {"time"}}
    times = z["time"]
    t = times[0]
    first = np.searchsorted(t, lo)
    end = np.searchsorted(t, hi - 3900, side="right")
    if (
        first < 299
        or end + 12 >= len(t)
        or not np.array_equal(t, np.arange(t[0], t[-1] + 1, 300))
        or not (times == t).all()
    ):
        raise ValueError("incomplete history")
    # Always retain a full context for the first origin, and one following symbol for the next-token loss.
    j = first - LENGTH + 1
    items = {k: v[:, j : end + 1] for k, v in z.items()}
    return items, assets


def origins(time, spacing=3600):
    ix = np.where(time[0, LENGTH - 1 : -1] % spacing == 0)[0] + LENGTH - 1
    return (np.arange(len(time))[:, None] * time.shape[1] + ix).ravel()


def chunks(time, rng):
    # A randomized offset each epoch. The initial padding positions only provide history.
    shift = rng.integers(LENGTH - WARM, size=(len(time), 1))
    starts = np.arange(0, time.shape[1] - LENGTH, LENGTH - WARM)
    starts = starts[None, :] + shift + (LENGTH - 1 - WARM)
    valid = starts + LENGTH < time.shape[1]
    starts = starts + np.arange(len(time))[:, None] * time.shape[1]
    return rng.permutation(starts[valid])


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "oct"
    d, s = load(name)
    print(name, len(s), len(origins(d["time"])), [v.shape for v in d.values()])
