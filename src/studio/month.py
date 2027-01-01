"""Produce portable, independent 30-day streams for the 16 held-out instruments.

Only hours with a full one-hour warm-up AND a subsequent buffered hour have
labels. The audit file is separate from the symbolic streams and is read by
the browser only after a forecast has been produced.
"""

from __future__ import annotations

import csv
import gzip
import io
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None

import numpy as np
from engine.market import CACHE, ROOT, NEW, GATE
from language.dataset import one
from language.lexicon import Lexicon
from language.stream import features
from studio.archive import emit, rounded
from tape import pack, unpack, N

SAMPLES = ROOT / "samples" / "december"


def write():
    SAMPLES.mkdir(parents=True, exist_ok=True)
    index = {}
    lex = Lexicon()
    with np.load(CACHE / "src/language/score/blind.npz") as scores:
        assets = list(scores["symbols"])
        assert assets == NEW
        timestamps = scores["t"].astype("i8")
        output = io.StringIO()
        csvfile = csv.writer(output, lineterminator="\n")
        names = ("word", "base", "candle", "raw", "raw_word", "shape", "soft")
        csvfile.writerow(["asset", "origin_utc_seconds", "gate_bp", "rv_bp", "rv_ratio", *names])
        answer = {}
        for i, s in enumerate(assets):
            d = one("blind", s)
            data = features(d, lex)
            c = data["ids"][:, :4]
            u = d["u"]
            t = d["t"]
            assert (np.diff(t) == 300).all() and len(t) == 30 * N
            packets = [pack(int(t[j + N - 1]), s, u, c[j : j + N]) for j in range(0, len(c), N)]
            stream = np.array([row for p in packets for row in unpack(p)["tokens"]])
            assert np.array_equal(c, stream)
            compressed = gzip.compress(b"".join(packets), compresslevel=6, mtime=0)
            (SAMPLES / f"{s}.qlm.gz").write_bytes(compressed)
            index[s] = base64.b64encode(compressed).decode()
            assert timestamps[0] >= t[0] - 300 + 90000 and timestamps[-1] + 3900 <= t[-1]
            actual = scores["actual"][:, i, 0].astype(float) * u[0]
            gate = GATE * u[0]
            ratio = scores["y"][:, i]
            assert np.allclose(actual / gate, ratio)
            matrix = np.column_stack([scores[k][:, i] for k in names])
            answer[s] = dict(gate=gate, rv=rounded(actual, 7), predictions=rounded(matrix, 9))
            for j, now in enumerate(timestamps):
                csvfile.writerow([s, now, gate, actual[j], actual[j] / gate, *matrix[j].astype(float)])
            print(s, len(compressed), len(timestamps), flush=True)
    (SAMPLES / "outcomes.csv.gz").write_bytes(gzip.compress(output.getvalue().encode(), mtime=0))
    emit("streams", dict(start=timestamps[0], end=timestamps[-1], markets=index), False)
    emit("scores", dict(t=timestamps, rows=answer, keys=list(names)))


if __name__ == "__main__":
    write()
