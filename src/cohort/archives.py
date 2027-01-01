"""Collect a historical cohort without re-screening for future availability.

The first gap in a market's archive terminates observation; missing files are
never padded with zeros. Dense months can be reconstructed from the exchange's
additive one-second tape with a cross-check against the independent minute file.
"""

from __future__ import annotations
import sys, gc, json, subprocess, tempfile, time
from pathlib import Path
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from cohort.select_markets import HOME, OUT, Missing, file, rows
from engine.market import cells, blocks, save, utc, iso
from engine.grid import grid
from exp.history import reducer
from exp.months import MONTHS
from study.stats import write


def names():
    return json.loads((OUT / "markets.json").read_text())["assets"]


def data_file(s, m, home=HOME):
    return home / "blocks" / f"{s}-{m}.npz"


def read_data(path, minute, prev, begin, last):
    with subprocess.Popen(["unzip", "-p", str(path)], stdout=subprocess.PIPE) as f:
        result = subprocess.run([reducer()], stdin=f.stdout, capture_output=True, check=True)
        if f.wait():
            raise RuntimeError("unzip failed")
    trade = np.frombuffer(result.stdout, "<f8").reshape(-1, 14)
    if len(trade) == 0:
        raise ValueError("empty archive")
    x = trade[trade[:, 0] * 15 < last]
    g = cells(x, begin, last, prev if prev is not None else minute[0, 1])
    np.testing.assert_allclose(g[3::4, 4], minute[:, 4], rtol=0, atol=1e-8)
    np.testing.assert_array_equal(g[:, 5].reshape(-1, 4).sum(1), minute[:, 6])
    np.testing.assert_allclose(g[:, 6].reshape(-1, 4).sum(1), minute[:, 5], rtol=2e-7, atol=0.005)
    np.testing.assert_allclose(
        ((g[:, 6] + g[:, 7]) / 2).reshape(-1, 4).sum(1), minute[:, 7], rtol=2e-7, atol=0.005
    )
    return g


def second(path, minute, begin, last):
    parts = []
    with ZipFile(path) as z, z.open(path.stem + ".csv") as f:
        for offset in range(0, last - begin, 86400):
            length = min(last - begin - offset, 86400)
            rs = np.loadtxt(f, delimiter=",", usecols=(0, 1, 2, 3, 4, 7, 8, 10, 6), max_rows=length)
            if begin >= utc("2025-01-01"):
                rs[:, [0, 8]] //= 1000
            np.testing.assert_array_equal(rs[:, 0] // 1000, begin + offset + np.arange(length))
            parts.append(grid(rs, minute[offset // 60 : (offset + length) // 60]))
    return np.vstack(parts)


def collect(s, m, previous, home=HOME, epoch="2025-04"):
    path = data_file(s, m, home)
    if path.is_file():
        with np.load(path) as z:
            return json.loads(str(z["report"])), float(z["end"])
    begin = utc(m + "-01")
    end = utc(str(np.datetime64(m, "M") + 1) + "-01")
    report = dict(market=s, month=m, start=begin, finish=begin)
    with tempfile.TemporaryDirectory(dir=home) as d:
        temp = Path(d)
        try:
            mp, ms = file(s, "1m", m, home / "index" if m == epoch else temp)
        except Missing:
            report["reason"] = "minute archive unavailable"
            return report, None
        minute = rows(mp)
        report["minutes"] = ms
        if m >= "2025-01":
            minute[:, [0, 8]] //= 1000
        relevant = np.arange(begin, end, 60) * 1000
        n = min(len(minute), len(relevant))
        bad = np.flatnonzero(minute[:n, 0] != relevant[:n])
        if len(bad):
            # Ignore an exactly duplicated timestamp only where the rows match.
            keep = np.r_[True, np.diff(minute[:, 0]) > 0]
            unique, rev = np.unique(minute[:, 0], return_inverse=True)
            _, first = np.unique(minute[:, 0], return_index=True)
            if np.array_equal(minute[first][rev], minute):
                minute = minute[first]
                n = min(len(minute), len(relevant))
                bad = np.flatnonzero(minute[:n, 0] != relevant[:n])
            if len(bad):
                n = int(bad[0])
        n = n // 5 * 5
        if not n:
            report["reason"] = "missing prefix"
            return report, None
        minute = minute[:n]
        last = begin + n * 60
        count = int(minute[:, 6].sum())
        if not count:
            report["reason"] = "no trades"
            return report, None
        kinds = ["trades", "1s"] if count <= 2100000 else ["1s", "trades"]
        for j, kind in enumerate(kinds):
            try:
                fp, digest = file(s, kind, m, temp)
                g = (
                    read_data(fp, minute, previous, begin, last)
                    if kind == "trades"
                    else second(fp, minute, begin, last)
                )
                report.update(source=kind, checksum=digest)
                break
            except (AssertionError, ValueError, Missing, subprocess.CalledProcessError) as problem:
                if j:
                    raise
                report["alternative"] = kind + " " + type(problem).__name__
        b, t = blocks(g, previous)
        report.update(
            finish=last, trades=count, rows=len(b), reason="complete" if last == end else "incomplete"
        )
        save(path, b=b, t=t, end=g[-1, 4], report=json.dumps(report))
        # Retain the verified aggregates for alternative token encoders.
        save(home / "cells" / path.name, g=g)
        return report, float(g[-1, 4])


def collect_one(s):
    rows = []
    prev = None
    for m in MONTHS:
        rep, prev = collect(s, m, prev)
        rows.append(rep)
        if rep["reason"] != "complete":
            break
    write(HOME / "coverage" / f"{s}.json", rows)
    print(s, len(rows), rows[-1]["reason"], iso(rows[-1]["finish"]), flush=True)


def run(symbols):
    reducer()
    errors = []
    with ThreadPoolExecutor(2) as pool:
        work = {pool.submit(collect_one, s): s for s in symbols}
        for f in as_completed(work):
            try:
                f.result()
            except Exception as exc:
                print("retry", work[f], repr(exc)[:170], flush=True)
                errors.append(work[f])
    if errors:
        raise RuntimeError(errors)
    if all((HOME / "coverage" / f"{s}.json").exists() for s in names()):
        write(
            OUT / "coverage.json",
            {s: json.loads((HOME / "coverage" / f"{s}.json").read_text()) for s in names()},
        )


if __name__ == "__main__":
    run(sys.argv[1:] or names())
