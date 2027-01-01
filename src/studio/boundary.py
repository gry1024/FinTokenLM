"""Historical estimates and uncertainty, directly from the matched experimental rows."""

from __future__ import annotations
from pathlib import Path
import sys
import csv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from studio.figures import ROOT, Chart, INK, SLATE, BLUE, TEAL, BORDER, GRID


def records(name):
    with (ROOT / name).open(encoding="utf8") as src:
        return list(csv.DictReader(src))


PANELS = [
    ("late", "A   139,968 个市场小时", BLUE),
    ("first", "B     95,071 个市场小时", TEAL),
]


def mark(c, x, y, color, index, r=6):
    if index == 0:
        c.dot(x, y, color, r + 1)
    else:
        c.box(x - r, y - r, 2 * r, 2 * r, color, 1, "white", 1.6)


def difference(c, x, y, row, color, index, fields, scale=1.0):
    a, lo, hi = [y(float(row[k]) * scale) for k in fields]
    c.line(x, lo, x, hi, color, 2.2)
    for v in [lo, hi]:
        c.line(x - 5, v, x + 5, v, color, 2)
    mark(c, x, a, color, index)


def tradeoff():
    c = Chart(
        1360,
        715,
        "什么样的提问，值得把五位留给一个行为词？",
        "左图观察时长从五分钟延长到一小时，行为词相对手工码由输转赢。右图接收者改问新题的比例增加时，原来领先的单题预测档开始落后。",
    )
    c.label(33, 45, "五位留给一个行为词，什么时候划算？", 29, INK, 700)
    for i, (_, label, color) in enumerate(PANELS):
        dx = 847 + i * 250
        mark(c, dx, 38, color, i)
        c.label(dx + 16, 45, label, 18, color, 550)
    c.line(32, 67, 1328, 67, INK, 2)
    c.line(681, 92, 681, 604, BORDER)
    c.label(32, 110, "同一时刻开始，等多久再看结果？", 24, INK, 700)
    c.label(32, 144, "相对手工码 C 的误差降幅，%", 19, SLATE)
    c.label(716, 110, "临时换问题，哪个编号更有用？", 24, INK, 700)
    c.label(716, 144, "单题概率档减行为词 W 的误差，× 1,000", 19, SLATE)
    origins = [86, 776]
    y0 = lambda z: 455 - 88 * z
    y1 = lambda z: 407 - 91 * z
    for i, (ticks, y) in enumerate([([-1, 0, 1, 2, 3], y0), ([-1, 0, 1, 2], y1)]):
        origin = origins[i]
        for n in ticks:
            c.line(origin, y(n), origin + 544, y(n), GRID if n else INK, 1 if n else 1.5)
            c.label(origin - 14, y(n) + 5, str(n).replace("-", "−"), 17, SLATE, 450, "end", True)
        c.label(origin + 8, 195 if i == 1 else 227, "W 更准", 17, SLATE)
        c.label(
            origin + 535,
            538 if i == 0 else 536,
            "C 更准" if not i else "单题更准",
            17,
            SLATE,
            450,
            "end",
        )
    left = records("experiments/meaning/timing/windows.csv")
    right = records("experiments/meaning/latequery/reuse/paired.csv")
    eq = records("experiments/meaning/latequery/reuse/crossings.csv")
    x0 = lambda n: 148 + n * 141
    x1 = lambda r: 805 + r * 467
    for i, (group, _, color) in enumerate(PANELS):
        pos = -8 if i == 0 else 8
        last = None
        for j, width in enumerate([5, 15, 30, 60]):
            x = x0(j) + pos
            row = next(
                r for r in left if r["group"] == group and r["wait"] == "0" and int(r["width"]) == width
            )
            val = float(row["gain_pct"])
            if last:
                c.line(*last, x, y0(val), color, 2, "6 4" if i else "none")
            difference(c, x, y0, row, color, i, ["gain_pct", "lo", "hi"])
            last = (x, y0(val))
            if i == 0:
                c.label(x0(j), 577, str(width) + " 分钟", 18, INK, 500, "middle")
            if j == 3:
                c.label(
                    x + (12 if i else 14),
                    y0(val) + (6 if i else 17),
                    f"+{val:.2f}",
                    18,
                    color,
                    650,
                    "start",
                    True,
                )

        def selected(r):
            return r["group"] == group and r["ref"] == "calibrated" and r["task"] == "RV"

        data = sorted((r for r in right if selected(r)), key=lambda r: float(r["r"]))
        c.line(
            x1(0),
            y1(1000 * float(data[0]["delta"])),
            x1(1),
            y1(1000 * float(data[-1]["delta"])),
            color,
            2.3,
            "8 4" if i else "none",
        )
        for row in data:
            a = float(row["r"])
            x = x1(a)
            difference(c, x, y1, row, color, i, ["delta", "low", "high"], 1000)
            if not i:
                c.label(x, 577, f"{a:.0%}", 18, INK, 500, "middle", True)
        r = float(next(v for v in eq if selected(v))["r"])
        cx = x1(r)
        h = 211 + i * 57
        c.line(cx, h + 8, cx, y1(0), color, 1.4, "5 4")
        c.dot(cx, y1(0), "white", 4.6, color)
        c.label(cx, h, f"{r:.1%}", 20, color, 650, "middle", True)
    c.label(354, 607, "观察时长  ·  从起报时刻起算", 17, SLATE, 500, "middle")
    c.label(1040, 607, "收件人改问新题的比例", 17, SLATE, 500, "middle")
    c.line(32, 626, 1328, 626, BORDER)
    c.label(
        33,
        657,
        "左图按五类事件等权评分。右图每次只问一题，原题是相对波动超过 1.3 倍，新题从六项中等概率抽取。",
        18,
        INK,
    )
    c.label(
        33,
        688,
        "两种比较都用 Brier。短线为各点 95% 配对区间。右图两条线穿过零的位置由历史均值计算，未估计交点的区间。",
        17,
        SLATE,
    )
    c.save("boundary")


if __name__ == "__main__":
    tradeoff()
