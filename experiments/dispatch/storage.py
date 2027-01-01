"""One codec per deployment. Fixed-length frames, compact tables and actual file sizes."""

from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from dispatch import coding
import numpy as np
from scipy.special import expit, logit

NET = ("xmean", "xsd", "0_weight", "0_bias", "3_weight", "3_bias", "6_weight", "6_bias")


def encoders(lex, ctrl):
    """The projected sender uses just nine output rows of the original trained network."""
    w = {k: lex[k] for k in NET}
    small = w.copy()
    names = lex["fields"].tolist()
    rows = [
        names.index("amplitude12>" + str(q)) for q in (0.45, 0.65, 0.85, 1.0, 1.3, 1.6, 2.2, 3.0)
    ]
    rows.append(names.index("count12>1.75"))
    for k in ("6_weight", "6_bias"):
        small[k] = small[k][rows]
    return dict(
        project=small,
        w={**w, **{k: lex[k] for k in ("book", "center", "factor")}},
        shape={k: lex[k] for k in ("xmean", "xsd", "shape")},
        exact_private={
            head + "_" + k: ctrl[head][k] for head in ("risk", "count") for k in (*NET, "cuts")
        },
    )


def write_npz(folder, name, **d):
    """Report compressed bytes on disk. Empty dependencies require no file."""
    if not d:
        return 0
    path = folder / (name + ".npz")
    np.savez_compressed(path, **d)
    return path.stat().st_size


def payload(data, name):
    """Asset order and valid mask are common metadata. Right-pad each UTC frame to a byte."""
    valid = data["valid"]
    width = coding.WIDTH[name]
    if not width:
        return b""
    if width == 64:
        return data["p__raw"][valid].astype("<f4").tobytes()
    code = data["code__" + name]
    stream = bytearray()
    for row, ok in zip(code, valid, strict=True):
        x = row[ok].astype(">u2")
        if np.any(x >= 1 << width):
            raise ValueError("invalid message width")
        fields = np.unpackbits(x.view("u1").reshape(-1, 2), axis=1)[:, -width:]
        stream.extend(np.packbits(fields).tobytes())
    return bytes(stream)


def unpack(blob, width, counts):
    if not width:
        return np.zeros(counts.sum(), dtype="u1")
    if width == 64:
        return np.frombuffer(blob, "<f4").reshape(-1, 2).astype(float)
    start = 0
    pieces = []
    scale = 1 << np.arange(width - 1, -1, -1, dtype="u2")
    for n in counts:
        end = start + (n * width + 7) // 8
        x = np.frombuffer(blob[start:end], dtype="u1")
        pieces.append(np.unpackbits(x, count=n * width).reshape(-1, width) @ scale)
        start = end
    return np.concatenate(pieces)


def cut_map(d, name):
    if name == coding.PARITY:
        return dict(centers3=d["centers3"])
    if name not in coding.PRODUCTS:
        return {}
    out = {}
    for j, b in enumerate(coding.PRODUCTS[name]):
        z = d[f"centers{b}"][j]
        out[f"cut{j}"] = 0.5 * (z[:, :-1] + z[:, 1:])
    return out


def reader(d, key, j):
    if key == "raw":
        return {}
    if key == coding.CONTINUOUS:
        return dict(coef=d["coef"][j])
    name = key.removesuffix("_logistic")
    b = coding.PRODUCTS.get(name, (5, 5))[j]
    size = {"none": 1, coding.PARITY: 8}.get(name, 1 << b)
    return dict(table=d["table__" + key][j, :, :size])


def receive(d, key, j, own_level, word):
    """Decode with one compact reader file and that user's side information only."""
    if key == "raw":
        return word[:, j]
    if key == coding.CONTINUOUS:
        b = d["coef"]
        return expit(b[own_level] + b[-1] * logit(word[:, j].clip(1e-6, 1 - 1e-6)))
    return d["table"][own_level, coding.local(key, j, own_level, word)]


def export(folder, m, lex, ctrl, d):
    dest = folder / "packets" / m
    dest.mkdir(exist_ok=True, parents=True)
    valid = d["valid"]
    rows = int(valid.sum())
    side = d["side"][valid]
    counts = valid.sum(1)
    sizes = {k: write_npz(dest, "encoder_" + k, **v) for k, v in encoders(lex, ctrl).items()}
    meta = write_npz(dest, "calendar", t=d["t"], assets=d["assets"], valid=valid)
    cuts = write_npz(dest, "levels", R=d["R"], N=d["N"])
    result = []
    wire = {}
    for key, width in coding.WIDTH.items():
        name = key.removesuffix("_logistic")
        channel = "raw" if width == 64 else name
        if channel not in wire:
            blob = payload(d, channel)
            (dest / (channel + ".bin")).write_bytes(blob)
            wire[channel] = (
                len(blob),
                unpack(blob, width, counts),
                write_npz(dest, "map_" + channel, **cut_map(d, name)),
            )
        size, word, book = wire[channel]
        network = (
            sizes["project"] if name.startswith("project_") or name == "raw" else sizes.get(name, 0)
        )
        tables = []
        raw_table = 0
        for j in (0, 1):
            table = reader(d, key, j)
            raw_table += sum(v.nbytes for v in table.values())
            tables.append(write_npz(dest, f"{key}_reader{j}", **table))
            pred = receive(table, key, j, side[:, j], word)
            if not np.array_equal(d["p__" + key][valid, j], pred):
                raise ArithmeticError((m, key, j, "bitstream mismatch"))
        deployed = network + book + sum(tables) + cuts + meta + size
        result.append(
            dict(
                period=m,
                name=key,
                bits=width,
                observations=rows,
                frames=len(valid),
                payload=size,
                calendar=meta,
                levels=cuts,
                network=network,
                encoding=book,
                reader0=tables[0],
                reader1=tables[1],
                reader_array=raw_table,
                shared=book + sum(tables) + size,
                all_bytes=deployed,
            )
        )
    return result


def report(folder, rows):
    by_name = {}
    for r in rows:
        fields = by_name.setdefault(r["name"], dict(period="all", name=r["name"], bits=r["bits"]))
        for k, v in r.items():
            if k not in ("period", "name", "bits"):
                fields[k] = fields.get(k, 0) + v
    all_rows = rows + list(by_name.values())
    for r in all_rows:
        for key in ("payload", "shared", "all_bytes"):
            r[key + "_per_row"] = r[key] / r["observations"]
    with open(folder / "costs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)


def main():
    from dispatch.run import model
    from cohort.panel import periods
    from engine.market import CACHE

    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("client", "blind", "cohort", "early"))
    p.add_argument("--out", type=Path, default=CACHE / "dispatch")
    a = p.parse_args()
    folder = a.out / a.group
    rows = []
    for m in ["blind"] if a.group == "blind" else periods(a.group):
        with np.load(folder / (m + ".npz")) as f:
            rows.extend(export(folder, m, *model(a.group, m), dict(f)))
    report(folder, rows)


if __name__ == "__main__":
    main()
