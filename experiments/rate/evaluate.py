"""Broadcast, unpack and score fixed protocols on coincident asset-hour panels."""

from __future__ import annotations

import csv
import io
import resource
import sys
from pathlib import Path
from time import process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from rate import channels as code
from rate.data import ORIGINAL, load, paths, periods, save

REFERENCES = {
    "none": "none",
    "W": "w_logistic",
    "shape": "shape_logistic",
    "exchange": "exchange_logistic",
    "specialists": "exact_private_logistic",
}
MATCH = {
    "P5": "project_parity_logistic",
    "S23": "project_local23_logistic",
    "S32": "project_local32_logistic",
    "S33": "project_local33_logistic",
    "S55": "project_local55_logistic",
    "C": "project_continuous",
}


def write(path, items):
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(items[0]))
        out.writeheader()
        out.writerows(items)


def mapping(data):
    if not data:
        return b""
    out = io.BytesIO()
    np.savez_compressed(out, **data)
    return out.getvalue()


def locations(counts, b):
    """Skip the zero tail of each frame. Missing instruments have no payload."""
    bits = counts * b
    pad = (-bits) % 8
    if not pad.any():
        return None, int(bits.sum())
    start = np.cumsum(pad) - pad
    return np.arange(bits.sum()) + np.repeat(start, bits), int(bits.sum() + pad.sum())


def pack(word, b, counts):
    if b == 0:
        return b""
    if b > 16:
        return word.astype("<f4" if b == 64 else "<f2").tobytes()
    if word.max() >= (1 << b):
        raise ArithmeticError("overflow")
    fields = np.unpackbits(word.astype(">u2").view("u1").reshape(-1, 2), axis=1)[:, -b:].ravel()
    addr, span = locations(counts, b)
    if addr is not None:
        dst = np.zeros(span, "u1")
        dst[addr] = fields
        fields = dst
    return np.packbits(fields).tobytes()


def unpack(blob, b, counts):
    """Only the valid instrument count of each time frame is needed for unpacking."""
    if b == 0:
        return np.zeros(counts.sum(), "u1")
    if b > 16:
        return np.frombuffer(blob, "<f4" if b == 64 else "<f2").reshape(-1, 2).astype(float)
    bits = np.unpackbits(np.frombuffer(blob, dtype="u1"))
    addr, _ = locations(counts, b)
    if addr is not None:
        bits = bits[addr]
    return bits.reshape(-1, b) @ (1 << np.arange(b - 1, -1, -1, dtype="u2"))


def send(v, key, r, c, params):
    if key in code.FLOATS:
        return v["specialists" if key == "T" else "p"]
    if key in code.SHARED:
        centers = params["centers3"] if key == "P5" else [params["0"], params["1"]]
        return code.parity(v, centers, (r, c))
    q = []
    for j, b in enumerate((r, c)):
        own = {k[:-1]: x for k, x in params.items() if k.endswith(str(j))}
        q.append(code.encode_axis(v, key[0], j, b, own).astype("u2"))
    return (q[0] << c) + q[1]


def decode(side, key, r, c, word, readers):
    cells = word.T if key in code.FLOATS else code.fields(word, c, key in code.SHARED)
    return np.column_stack(
        [code.receive(readers[j], side[:, j], cells[j], key[0], b) for j, b in enumerate((r, c))]
    )


def alignment(record, name, v, p, word, reader):
    """Verify probabilities, table entries and IDs against published dispatch outputs."""
    if name not in MATCH:
        return
    official = MATCH[name]
    valid = v["valid"]
    if not np.array_equal(p, record["p__" + official][valid]):
        raise ArithmeticError(
            f"forecast mismatch {name}, maximum {np.abs(p - record['p__' + official][valid]).max()}"
        )
    if name != "C":
        base = official.removesuffix("_logistic")
        if not np.array_equal(word, record["code__" + base][valid]):
            raise ArithmeticError("code mismatch " + name)
        for j in range(2):
            table = reader[j]["table"]
            if not np.array_equal(table, record["table__" + official][j, :, : table.shape[1]]):
                raise ArithmeticError("reader mismatch " + name)


def hit(p, y, mask, slots):
    """Expected realized positives among the top slots with uniform boundary ties."""
    ranked = np.full(mask.shape, -np.inf)
    ranked[mask] = p
    k = np.minimum(slots, mask.sum(1))
    boundary = np.sort(ranked, axis=1)[np.arange(len(k)), -k]
    high = (ranked > boundary[:, None]) & mask
    tied = (ranked == boundary[:, None]) & mask
    frac = (k - high.sum(1)) / tied.sum(1).clip(1)
    filled = np.zeros(mask.shape)
    filled[mask] = y
    return (filled * high).sum(1) + frac * (filled * tied).sum(1)


def score(p, y, valid, comp):
    count = valid.sum(1)
    pos = np.repeat(np.arange(len(count)), count)
    rows = []
    bins = []
    for j in range(2):
        x, truth = p[:, j], y[:, j]
        q = x.clip(1.0e-6, 1.0 - 1.0e-6)

        def by_hour(v):
            return np.bincount(pos, v, minlength=len(count))

        b = np.minimum((x * 10).astype("i4"), 9)

        def bin_sum(v, b=b):
            return np.bincount(b, v, minlength=10)

        bins.append(np.column_stack([bin_sum(np.ones(len(x))), bin_sum(x), bin_sum(truth)]))
        rows.append(
            np.column_stack(
                [
                    by_hour((x - truth) ** 2),
                    by_hour(-(truth * np.log(q) + (1 - truth) * np.log1p(-q))),
                    by_hour(x),
                    hit(x, truth, valid, 3),
                    hit(x, truth, valid, 1),
                    by_hour((x - comp[:, j]) ** 2),
                ]
            )
        )
    return np.stack(rows, axis=1), np.stack(bins)


def reference(record, method, key, v):
    mask = v["valid"]
    table = record["table__" + method]
    if key == "none":
        bits, kind = 0, "none"
        read = [{"table": table[j, :, :1]} for j in range(2)]
    else:
        bits, kind = (
            (10, "exact_private") if key == "specialists" else (5, key if key != "W" else "w")
        )
        read = [{"table": table[j]} for j in range(2)]
    word = record["code__" + method.removesuffix("_logistic")][mask]
    y = record["p__" + method][mask]
    return bits, kind, read, word, y


def evaluate(group, m):
    directory, folder = paths(group, m)
    spec = load(directory / "quantizers.npz")
    data = load(folder / "evaluation.npz")
    count = data["valid"].sum(1)
    samples = len(data["side"])
    archive = ORIGINAL / group
    with (archive / "costs.csv").open() as stream:
        original = {r["name"]: r for r in csv.DictReader(stream) if r["period"] == m}
    inputs = {k: data[k] for k in ("p", "side", "specialists")}
    entries = []
    metrics = []
    bins = []
    with (folder / "channels.bin").open("wb") as bank, np.load(archive / (m + ".npz")) as record:
        target = record["p__project_continuous"][data["valid"]]

        def store(
            key, r, c, b, kind, params, readers, teacher_time, word, encode_time, reference_p=None
        ):
            began = process_time()
            blob = pack(word, b, count)
            sent = process_time()
            received = unpack(blob, b, count)
            if reference_p is None:
                p = decode(data["side"], key, r, c, received, readers)
            else:
                p = np.column_stack(
                    [
                        reader["table"][
                            data["side"][:, j],
                            code.coding.local(kind, j, data["side"][:, j], received),
                        ]
                        for j, reader in enumerate(readers)
                    ]
                )
            seen = process_time()
            if reference_p is not None and not np.array_equal(p, reference_p):
                raise ArithmeticError("reference changed: " + key)
            alignment(record, key, data, p, received, readers)
            if b <= 16 and not np.array_equal(received, word):
                raise ArithmeticError("packet roundtrip failed")
            package = [mapping(z) for z in (params, *readers)]
            start = bank.tell()
            for part in (blob, *package):
                bank.write(part)
            pub = sum(map(len, package))
            arrays = sum(a.nbytes for component in (params, *readers) for a in component.values())
            if reference_p is None:
                kind = "exact_private" if key.startswith(("D", "T")) else "project_parity"
            base = original[kind]
            total = len(blob) + pub + sum(int(base[k]) for k in ("network", "calendar", "levels"))
            if key in MATCH:
                old = original[MATCH[key]]
                if (int(old["payload"]), int(old["shared"])) != (len(blob), len(blob) + pub):
                    raise ArithmeticError("published size mismatch " + key)
            if b <= 16:
                freq = np.bincount(received)
                freq = freq[freq > 0]
                f = freq / freq.sum()
                active = len(freq)
                entropy = -(f * np.log2(f)).sum()
            else:
                active, entropy = 0, 0.0
            if key in code.SHARED:
                unicast = sum(int(((count * x + 7) // 8).sum()) for x in (r, c))
            elif b <= 16 and reference_p is not None and key not in ("specialists", "none"):
                unicast = 2 * len(blob)
            else:
                unicast = sum(int(((count * x + 7) // 8).sum()) for x in (r, c))
            entries.append(
                {
                    "name": key,
                    "r": r,
                    "c": c,
                    "bits": b,
                    "rows": samples,
                    "frames": len(count),
                    "offset": start,
                    "wire": len(blob),
                    "encoder": len(package[0]),
                    "reader0": len(package[1]),
                    "reader1": len(package[2]),
                    "shared": len(blob) + pub,
                    "raw": len(blob) + arrays,
                    "total": total,
                    "unicast": unicast,
                    "network": int(base["network"]),
                    "active": active,
                    "entropy": entropy,
                    "mapping_s": teacher_time[0],
                    "calibration_s": teacher_time[1],
                    "emit_s": encode_time,
                    "pack_s": sent - began,
                    "read_s": seen - sent,
                }
            )
            scores, cal = score(p, data["y"], data["valid"], target)
            metrics.append(scores)
            bins.append(cal)

        for key, method in REFERENCES.items():
            b, kind, reader, word, pr = reference(record, method, key, data)
            j = 5 if key == "specialists" else b
            store(key, j, j, b, kind, {}, reader, (np.nan, np.nan), word, np.nan, pr)
        for key, r, c, b in code.candidates():
            params, reader, times = code.protocol(spec, key)
            before = process_time()
            w = send(inputs, key, r, c, params)
            store(key, r, c, b, None, params, reader, times, w, process_time() - before)

    write(folder / "manifest.csv", entries)
    y = data["y"]
    pos = np.repeat(np.arange(len(count)), count)
    hits = np.stack([np.bincount(pos, y[:, j], minlength=len(count)) for j in range(2)], axis=1)
    save(
        folder / "metrics.npz",
        t=data["t"],
        n=count,
        observed=hits,
        methods=np.array([row["name"] for row in entries]),
        cal=np.stack(bins),
        results=np.stack(metrics),
        fields=np.array(["brier", "nll", "forecast", "top3", "top1", "mse_to_c"]),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        group = sys.argv[1]
        for month in sys.argv[2:] or periods(group):
            start = process_time()
            evaluate(group, month)
            print(
                group,
                month,
                round(process_time() - start, 2),
                resource.getrusage(0).ru_maxrss,
                flush=True,
            )
