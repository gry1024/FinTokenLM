"""Pack a dated forecast archive separately from its 22 outcomes per hour."""

from __future__ import annotations
from pathlib import Path
import sys, json
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
from meaning.transfer.read import dictionary, load, WIDTHS
from engine.market import utc

FILES = HERE / "mail"


def align(z):
    t, idx = z["t"].astype("i8"), z["asset"]
    # Start + number of consecutive eligible hours per month. The last
    # hour of the month would cross the label boundary and is absent.
    frames = []
    for m in range(8, 12):
        first = utc(f"2026-{m:02d}-01")
        end = utc(f"2026-{m + 1:02d}-01")
        frames.append([first, (end - first) // 3600 - 1])
    stamps = np.concatenate([s + 3600 * np.arange(n) for s, n in frames])
    layout = []
    order = []
    for i, name in enumerate(z["assets"]):
        where = np.flatnonzero(idx == i)
        assert np.array_equal(t[where], stamps[: len(where)])
        if len(where):
            layout.append([str(name), len(where)])
            order.append(where)
    return dict(months=frames, series=layout), np.concatenate(order)


def pack(v, bits):
    return np.packbits(((v[:, None] >> np.arange(bits - 1, -1, -1)) & 1).astype("u1")).tobytes()


def header(meta):
    return (json.dumps(meta, separators=(",", ":")) + "\n").encode("ascii")


def write():
    FILES.mkdir(exist_ok=True, parents=True)
    raw = load()
    layout, order = align(raw)
    col = raw["arms"].tolist()
    tab = dictionary()
    with np.load(HERE / "encoder.npz") as f:
        fields = f["lex__fields"][-22:].tolist()
    for key in ["W", "V", "C", "S", "H", "D", "P", "Q"] + WIDTHS:
        values = tab[key][:, -22:]
        b = int(np.log2(len(values)))
        h = header(dict(format="Q22", version="2026-07", arm=key, bits=b, fields=fields, **layout))
        table = np.rint(values * 10000).astype("<u2").tobytes()
        payload = pack(raw["codes"][order, col.index(key)], b)
        (FILES / (key + ".q22")).write_bytes(h + table + payload)
        print(
            key,
            "index",
            len(h),
            "lookup",
            len(table),
            "codes",
            len(payload),
            "total",
            len(h + table + payload),
        )
    y = np.unpackbits(raw["labels"], count=66, axis=1)[:, 44:]
    (FILES / "market.y22").write_bytes(
        header(dict(format="Y22", **layout)) + np.packbits(y[order]).tobytes()
    )


if __name__ == "__main__":
    write()
