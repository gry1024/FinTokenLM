"""Read an archived payload without the original forecasting model. NumPy and SciPy only."""

import csv
import io
from pathlib import Path

import numpy as np
from scipy.special import expit, logit


def read_map(block):
    if not block:
        return {}
    with np.load(io.BytesIO(block)) as data:
        return dict(data)


def delivery(folder, key):
    path = Path(folder)
    with open(path / "manifest.csv") as f:
        info = next(r for r in csv.DictReader(f) if r["name"] == key)
    with open(path / "channels.bin", "rb") as f:
        f.seek(int(info["offset"]))
        message = f.read(int(info["wire"]))
        sender, risk, pace = [
            read_map(f.read(int(info[tag]))) for tag in ("encoder", "reader0", "reader1")
        ]
    return info, message, sender, (risk, pace)


def words(message, bits, count):
    if bits == 0:
        return np.zeros(sum(count), dtype="u1")
    if bits > 16:
        return np.frombuffer(message, "<f4" if bits == 64 else "<f2").reshape(-1, 2).astype(float)
    begin = 0
    pieces = []
    scale = 2 ** np.arange(bits - 1, -1, -1, dtype="u2")
    for n in count:
        end = begin + (n * bits + 7) // 8
        bits_in = np.unpackbits(np.frombuffer(message[begin:end], dtype="u1"), count=n * bits)
        pieces.append(bits_in.reshape(n, bits) @ scale)
        begin = end
    return np.concatenate(pieces)


def receive(info, table, word, local, j):
    """Only one local level, a broadcast word, and one reader table."""
    name = info["name"]
    right = int(info["c"])
    if name in ("C", "H", "T"):
        x = word[:, j]
    else:
        if name in ("none", "W", "shape"):
            z = word
        elif name == "exchange":
            z = (word.astype("i4") - local) % 32
        elif name.startswith("P"):
            a = word >> (right - 1)
            z = a if j == 0 else ((word & ((1 << (right - 1)) - 1)) << 1) + (a & 1)
        else:
            z = word >> right if j == 0 else word & ((1 << right) - 1)
        if "table" in table:
            return table["table"][local, z]
        if "level" in table:
            return table["level"][local]
        if name[0] == "A":
            x = table["line"][z]
        else:
            b = int(info["c" if j else "r"])
            x = np.sin((z + 0.5) * (0.5 * np.pi / (1 << b))) ** 2
    co = table["coef"]
    return expit(co[local] + co[-1] * logit(x.clip(1.0e-6, 1.0 - 1.0e-6)))


def replay(folder, key, side, count):
    info, message, _, reader = delivery(folder, key)
    word = words(message, int(info["bits"]), count)
    return np.column_stack([receive(info, reader[j], word, side[:, j], j) for j in (0, 1)])


if __name__ == "__main__":
    import sys

    directory = Path(sys.argv[1])
    with np.load(directory / "evaluation.npz") as raw:
        states = raw["side"]
        counts = raw["valid"].sum(1)
        truth = raw["y"]
    for k in sys.argv[2:] or ("none", "S22", "P4", "P5", "F44", "C"):
        forecast = replay(directory, k, states, counts)
        print(k, np.square(forecast - truth).mean(0))
