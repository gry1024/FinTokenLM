"""Rebuild two historical sender/receiver alerts from the bytes, using only Python 3."""

from argparse import ArgumentParser
from pathlib import Path
from math import sqrt, log, exp, isclose
import json

ROOT = Path(__file__).resolve().parent


def read(filename):
    line = (ROOT / filename).read_text(encoding="utf-8")
    return json.loads(line.split("=", 1)[1].strip().rstrip(";"))


def decode(frame):
    n = int(frame, 16)
    assert len(frame) == 20
    return [(n >> (5 * (15 - i))) & 31 for i in range(16)]


def observe(row):
    assert len(row["blocks"]) == 12
    rv = sqrt(sum(x * x for x in row["blocks"]))
    assert isclose(rv, row["rv"], abs_tol=1e-10)
    return rv, rv > row["gate"]


def forecast(row, p, q, cut):
    rv, event = observe(row)
    result = ("命中" if event else "误报") if q >= cut else ("漏报" if event else "未触发且未越线")
    return f"{row['symbol']:<5}  {p:>7.2%} → {q:>7.2%}   实现波动 {rv:>6.2f} bp   警戒线 {row['gate']:>6.2f} bp   {result}"


def replay(tick, cut, ref):
    ids = decode(tick["hex"])
    i = tick["focus"]
    local = tick["senders"][i]
    p = tick["base"][local["R"]]
    q = tick["table"][local["R"]][ids[i]]
    assert isclose(q, tick["checks"]["source"], rel_tol=0, abs_tol=1e-12)
    for row in tick["senders"]:
        observe(row)

    remote = tick["receiver"]
    m = sum(tick["score"][k] for k in ids) / 16
    diff = max(-1.25, min(1.25, remote["rate"] * (m - remote["local"])))
    x = min(max(remote["x"], 1e-6), 1 - 1e-6)
    corrected = 1 / (1 + exp(-log(x / (1 - x)) - diff))
    assert isclose(corrected, tick["checks"]["remote"], rel_tol=0, abs_tol=1e-12)
    print(tick["utc"], "UTC  ", tick["hex"])
    print(f"  16 枚编号  {' '.join(map(str, ids))}")
    print(
        f"  {local['symbol']} 的波动档 {local['R']}，编号 {ids[i]} = {ids[i] // 4:03b} {ids[i] % 4:02b}，远端对数胜算修正 {diff:+.6f}"
    )
    print(" ", forecast(local, local.get(ref, p), q, cut))
    print(" ", forecast(remote, remote.get(ref, x), corrected, cut))


def compare(role, panel, ref, threshold):
    g = panel["groups"]
    base = g[ref]
    model = g["J32"]
    rows = [str(i) for i in range(5, 41)]
    for k, t in g.items():
        for i in rows:
            tp, fp, more, lost, extra, fewer = t[i]
            assert tp + more - lost == model[i][0]
            assert fp + extra - fewer == model[i][1]
            assert 0 <= tp <= panel["events"] and 0 <= fp <= panel["n"] - panel["events"]
    tp, fp, more, lost, extra, fewer = base[str(threshold)]
    gain = 100 * (1 - model["brier"] / base["brier"])
    intervals = base["intervals"][str(threshold)]
    label = "发送者自己" if role == "sender" else "跨币接收者"
    print(f"  {label}  n={panel['n']:,}   Brier 相对降幅 {gain:+.3f}%")
    print(
        f"    命中 {tp} → {tp + more - lost}   新增 {more}   丢失 {lost}   净变化 {more - lost:+d}"
    )
    print(
        f"    误报 {fp} → {fp + extra - fewer}   新增 {extra}   撤销 {fewer}   净变化 {extra - fewer:+d}"
    )

    print(f"    95% 配对区间   命中 {intervals[0]}   误报 {intervals[1]}")


if __name__ == "__main__":
    cmd = ArgumentParser(description=__doc__)
    cmd.add_argument("--threshold", type=int, choices=range(5, 41), default=20, metavar="5..40")
    cmd.add_argument("--reference", choices=["none", "W", "D5", "Grid"], default="none")
    args = cmd.parse_args()
    print(f"从 {args.reference} 到 J32，提醒概率 ≥ {args.threshold}%")
    for tick in read("ticks.js"):
        replay(tick, args.threshold / 100, args.reference)
    print(f"全年配对变化，J32 比 {args.reference}，门槛 {args.threshold}%")
    for label, values in read("year.js").items():
        compare(label, values, args.reference, args.threshold)
