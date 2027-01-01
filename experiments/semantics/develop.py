"""Development data only. Separates month construction, matching, and outcome reporting."""

from pathlib import Path
from datetime import datetime, timezone
import csv
import gzip
import json
import os
import resource
import sys
import time

os.environ.update(
    OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""
)
from score import *

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT.parent) / _sub)) if (Path(ROOT.parent) / _sub).is_dir() else None
from language.dataset import one, SOURCE
from language.tape import labels, GATE
from language.lexicon import Lexicon

OUT = ROOT / "data/results"
OUT.mkdir(exist_ok=True)


def utc(m):
    return int(datetime(2026, m, 1, tzinfo=timezone.utc).timestamp())


def iso(t):
    return datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%d %H:%M")


def write(file, data):
    (OUT / file).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1) + "\n")


def save_pairs(month, assets, t, r, pairs, book):
    a, b = selected(pairs, r, book).T
    n = len(t)
    cols = [
        "utc",
        "origin",
        "a",
        "b",
        "i",
        "p",
        "d",
        "w_high",
        "w_low",
        "past1_high",
        "past1_low",
        "past6_high",
        "past6_low",
        "p_high",
        "p_low",
        "ratio_high",
        "ratio_low",
        "event_high",
        "event_low",
    ]
    examples = []
    seen = set()
    with gzip.open(OUT / f"pairs_{month}.csv.gz", "wt", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for j in np.lexsort((b // n, a // n, t[a % n])):
            hi, lo = a[j], b[j]
            stamp = int(t[hi % n])
            hiw, low = int(r[hi, W]), int(r[lo, W])
            row = [
                iso(stamp),
                stamp,
                assets[hi // n],
                assets[lo // n],
                *r[hi, :3].astype(int).tolist(),
                hiw,
                low,
                float(r[hi, V1]),
                float(r[lo, V1]),
                float(r[hi, V6]),
                float(r[lo, V6]),
                float(book[hiw, 0]),
                float(book[low, 0]),
                float(r[hi, AMP]),
                float(r[lo, AMP]),
                int(r[hi, Y.start]),
                int(r[lo, Y.start]),
            ]
            wr.writerow(row)
            period = min(3, (stamp // 86400 - utc(month) // 86400) // 7)
            if period not in seen and row[4] > 0 and row[5] > 0:
                seen.add(period)
                case = dict(zip(cols, row))
                case["period"] = period
                case["history_high"] = dict(zip(FEATURES, r[hi, OBS].tolist()))
                case["history_low"] = dict(zip(FEATURES, r[lo, OBS].tolist()))
                examples.append(case)
    return examples


def cases_detail(cases, lex):
    for case in cases:
        for side, key in (("a", "high"), ("b", "low")):
            data = one("dev", case[side])
            j = np.searchsorted(data["t"], case["origin"])
            sl = slice(j - 11, j + 14)
            x, k = data["x"][sl], data["k"][sl]
            _, _, _, code, _ = lex.encode(x, k)
            case[key + "_tape"] = dict(
                columns=["end", "i", "p", "d", "w", "vol", "minute_vol", "r", "n", "flow", "peak", "q"],
                rows=[
                    [int(stamp), *map(int, ipd), int(word), *map(float, a)]
                    for stamp, ipd, word, a in zip(data["t"][sl], data["c"][sl], code, data["a"][sl])
                ],
                units=data["u"].tolist(),
            )
            del data


def make():
    start = time.perf_counter()
    lex = Lexicon()
    book = dictionary(lex)
    results = {}
    cases = []
    for month in (9, 10, 11):
        assets, t, r = collect(
            ((s, one("dev", s)) for s in SOURCE), lex, labels, utc(month), utc(month + 1), GATE
        )
        print("month", month, len(t), r.shape, round(time.perf_counter() - start, 1), flush=True)
        pairs = match(t, r)
        if month == 9:
            frozen = freeze(r, pairs)
            write("frozen.json", frozen)
        results[month] = evaluate(assets, t, r, book, frozen, pairs)
        selected_cases = save_pairs(month, assets, t, r, pairs, book)
        if month in (10, 11):
            cases.extend(selected_cases)
        print("matches", len(pairs), results[month]["endpoints"][ENDPOINTS[0]], flush=True)
        write(f"month_{month}.json", results[month])
        del r, pairs
    tests = replication(results[10], results[11])
    write("replication.json", tests)
    cases_detail(cases, lex)
    write("cases.json", cases)
    print(
        "seconds",
        round(time.perf_counter() - start, 1),
        "peak MiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


if __name__ == "__main__":
    make()
