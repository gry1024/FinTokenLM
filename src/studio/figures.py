"""Recreate the report's original vector charts from the published rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import ROOT

INK, SLATE = "#172741", "#52617A"
BLUE, TEAL, RUST, LILAC = "#244CA9", "#08695B", "#A8411E", "#6247BC"
BORDER, GRID = "#C9D5E3", "#DFE6F0"
DEST = ROOT / "docs/images"


class Chart:
    def __init__(self, w, h, title, desc):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            '<style>text{font-family:Inter,Arial,"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}.id{font-family:"SFMono-Regular",Consolas,"Liberation Mono",monospace}</style>',
        ]
        self.box(0, 0, w, h, "white")

    def box(self, x, y, w, h, color, radius=0, outline="none", width=1):
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{radius}" fill="{color}" stroke="{outline}" stroke-width="{width}"/>'
        )

    def label(self, x, y, text, size=19, color=INK, bold=400, anchor="start", code=False):
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}" class="{"id" if code else "label"}">{escape(str(text))}</text>'
        )

    def line(self, x1, y1, x2, y2, color=BORDER, width=1, dash="none"):
        self.parts.append(
            f'<path d="M{x1:g} {y1:g} L{x2:g} {y2:g}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}" fill="none"/>'
        )

    def dot(self, x, y, color, r=6, stroke="white"):
        self.parts.append(
            f'<circle cx="{x:g}" cy="{y:g}" r="{r}" fill="{color}" stroke="{stroke}" stroke-width="2"/>'
        )

    def save(self, name):
        DEST.mkdir(exist_ok=True)
        (DEST / (name + ".svg")).write_text("\n".join(self.parts + ["</svg>"]) + "\n", encoding="utf-8")


def atom():
    from engine.market import blocks, GATE
    from engine.codec import AT
    from language.tape import prepare
    from language.lexicon import Lexicon, project

    g = np.loadtxt(ROOT / "samples/ATOM.csv", skiprows=1, delimiter=",")
    g[:, 0] /= 15
    b, t = blocks(g)
    u = np.array(json.loads((ROOT / "src/models/units.json").read_text())["ATOM"])
    x, k, _, p = prepare(b, t, u)
    lex = Lexicon()
    a, _, z, w, _ = lex.encode(x, k)
    d = lex.d
    fields = d["fields"].tolist()
    q = project(a, d)
    dist = np.linalg.norm(z[-1] - d["book"], axis=1)
    near, alt = np.argsort(dist)[:2]
    tick = int(t[-1])
    with np.load(ROOT / f"data/live/language/pred/{tick}.npz") as fp:
        o = dict(fp)
    h = json.loads((ROOT / f"data/live/actual/{tick}.json").read_text())
    i = o["assets"].tolist().index("ATOM")
    real = h["rv"][h["assets"].index("ATOM")]
    assert (o["context"][i] == np.column_stack([p, w])[-288:]).all()
    c = Chart(
        1350,
        784,
        "ATOM 的最后一个词",
        "过去一小时的五分钟成交活动与行为词。用 66 项预测给最后五分钟归类。完整序列给出的下一小时风险对比。",
    )
    c.label(32, 44, "把一小时的交易读成 12 个词", 30, INK, 700)
    c.label(1318, 42, "ATOM / USDT      2026.12.31    北京时间", 19, SLATE, 500, "end")
    c.line(32, 68, 1318, 68, INK, 2)
    c.label(32, 107, "每格五分钟", 20, INK, 600)
    c.label(32, 148, "成交笔数", 18, SLATE)
    c.label(32, 214, "波动 / bp", 18, SLATE)
    c.label(32, 260, "行为词", 18, SLATE)
    x0, dx = 174, 94
    c.box(x0 + 11 * dx + 1, 83, dx - 2, 195, "#EBF0FE", 7, BLUE, 1.5)
    for j in range(12):
        x = x0 + (j + 0.5) * dx
        idx = int(w[j - 12])
        nv = int(b[j - 12, 4])
        bp = b[j - 12, 11]
        height = 58 * nv / b[-12:, 4].max()
        c.box(x - 19, 178 - height, 38, height, "#F8C399" if nv > 100 else "#B2C6F2", 3)
        c.label(x, 168 - height, nv, 18, INK, 600, "middle")
        c.label(x, 214, f"{bp:.1f}", 18, SLATE, 400, "middle")
        fill = (
            "#244CA9"
            if j == 11
            else "#D8E4FF"
            if idx == near
            else "#E1DDFB"
            if idx == alt
            else "#EEF1F6"
        )
        c.box(x - 37, 228, 74, 42, fill, 5)
        c.label(
            x,
            256,
            f"W{idx:02}",
            21,
            "white" if j == 11 else BLUE if idx == near else LILAC if idx == alt else INK,
            700,
            "middle",
            True,
        )
    c.line(x0, 178, x0 + 12 * dx, 178)
    for j in range(0, 13, 3):
        x = x0 + j * dx
        c.line(x, 274, x, 283, SLATE, 1.5)
        c.label(x, 305, f"{19 + (30 + j * 5) // 60:02}:{(30 + j * 5) % 60:02}", 17, SLATE, 500, "middle")
    c.line(32, 329, 1318, 329)
    c.line(689, 354, 689, 684)
    c.label(32, 375, "最后一格为什么写成 W04？", 24, INK, 700)
    c.label(32, 410, "从 66 项条件概率中选出四项。距离由全部 66 项计算。", 17, SLATE)
    head = [
        [32, "接下来会发生什么", INK],
        [343, "本次", INK],
        [477, f"W{near:02} 中心", BLUE],
        [604, f"W{alt:02} 中心", LILAC],
    ]
    for x, label, col in head:
        c.label(x, 453, label, 18, col, 600, "start" if x == 32 else "middle")
    c.box(418, 464, 118, 173, "#ECF1FE", 5)
    for j, (key, label) in enumerate(
        [
            ("amplitude3>1.0", "15 分钟波动加快"),
            ("count3>1.0", "15 分钟成交加快"),
            ("amplitude12>1.0", "一小时波动加快"),
            ("count12>1.0", "一小时成交加快"),
        ]
    ):
        n = fields.index(key)
        y = 494 + j * 42
        c.label(32, y, label, 19, INK)
        for (x, _, col), v in zip(head[1:], [q[-1, n], *d["profile"][[near, alt], n]]):
            c.label(x, y, f"{v:.1%}", 19, col, 600 if x == 477 else 400, "middle", True)
    c.label(32, 676, "到本次预测的加权距离", 17, SLATE)
    for index, (x, _, color) in zip([near, alt], head[2:]):
        c.label(x, 676, f"{dist[index]:.2f}", 19, color, 700, "middle", True)
    c.label(724, 375, "读完一天，下一小时会越线吗？", 24, INK, 700)
    c.label(724, 410, "三个种子的直接预测取平均。虚线为通知人来查的门槛。", 17, SLATE)
    x0 = 843
    mul = 1190
    for j, (arm, label, col) in enumerate(
        [
            ("base", "去词", SLATE),
            ("word", "加词", BLUE),
            ("raw", "连续", TEAL),
            ("candle", "分钟线", SLATE),
        ]
    ):
        y = 489 + j * 43
        pv = o[arm][i, AT]
        c.label(724, y + 7, label, 19, col, 600 if arm == "word" else 400)
        c.box(x0, y - 10, mul * pv, 19, col, 2)
        c.label(x0 + mul * pv + 15, y + 7, f"{pv:.2%}", 19, col, 600, "start", True)
    c.line(x0, 460, x0, 648, SLATE)
    c.line(x0 + mul * 0.2, 459, x0 + mul * 0.2, 646, RUST, 2, "5,4")
    c.label(x0 + mul * 0.2, 449, "20%", 18, RUST, 700, "middle", True)
    c.label(
        724, 676, f"21:35 结算      实测 {real:.2f} bp，低于警戒线 {u[0] * GATE:.2f} bp。", 19, TEAL, 600
    )
    c.line(32, 708, 1318, 708)
    c.label(
        32,
        739,
        "加快指单位时间的波动强度或成交笔数超过此前一小时的水平。15 分钟从 20:30 开始，一小时从 20:35 开始。",
        17,
        SLATE,
    )
    c.label(
        32,
        767,
        "词中心给出构词月同类片段的平均预测。右侧比较的是两个分别训练的读者，去词时删除了一整天的 W。",
        17,
        SLATE,
    )
    c.save("atom")


def complement():
    """Only the 25% share was locked. The other shares describe the loss surface."""
    from proof.read import load

    src = ROOT / "experiments/prior/results"
    letter = json.loads((src / "quarter.json").read_text(encoding="utf-8"))
    groups = [("transfer", "另外 30 个市场", BLUE), ("prior", "更早 14 个市场", TEAL)]
    c = Chart(
        1400,
        690,
        "两套模型为什么能互补",
        "左边是组合相对连续对照的降损曲线，右边是固定四分之一权重后各自重训的不同对照。",
    )
    c.label(30, 44, "让行为读者修正连续模型，修正多少才合适？", 30, INK, 700)
    for j, (_, name, col) in enumerate(groups):
        x = 928 + j * 233
        c.dot(x, 35, col, 8) if j == 0 else c.box(x - 7, 28, 14, 14, col)
        c.label(x + 17, 43, name, 19, INK, 600)
    c.line(30, 70, 1370, 70, INK, 2)
    c.label(30, 115, "改变行为读者的权重", 23, INK, 700)
    c.label(30, 151, "相对单用连续模型 X 的 Brier 降幅（%）", 18, SLATE)
    c.label(665, 115, "固定四分之一，与其他读法相比", 23, INK, 700)
    c.label(665, 151, "固定方案比每一种对照少犯多少错？相对 Brier 降幅（%）", 18, SLATE)
    x = lambda t: 109 + 471 * t
    y = lambda t: 185 + (0.60 - t) * 178
    for v in (0.5, 0, -0.5, -1, -1.5):
        c.line(x(0), y(v), x(1), y(v), GRID if v else INK, 1 if v else 1.6)
        c.label(89, y(v) + 6, f"{v:+.1f}" if v else "0", 17, SLATE, 500, "end", True)
    for alpha in (0, 0.25, 0.5, 0.75, 1):
        c.line(x(alpha), y(-1.5), x(alpha), y(-1.5) + 6)
        c.label(
            x(alpha),
            591,
            f"{alpha:.0%}",
            18,
            SLATE if alpha != 0.25 else INK,
            700 if alpha == 0.25 else 400,
            "middle",
            True,
        )
    c.label(358, 622, "行为读者 T 在组合中的占比", 17, INK, 500, "middle")
    c.line(x(0.25), 169, x(0.25), y(-1.5), RUST, 1.5, "5,5")
    c.label(x(0.25) + 11, 192, "事先固定 25%", 17, RUST, 600)
    c.line(628, 103, 628, 608)
    fx = lambda t: 938 + 440 * t
    panels = [
        ("raw", "只用连续模型 X"),
        ("base", "第二套去掉 W"),
        ("repeat", "第二套另训 X"),
        ("shape", "第二套读形态"),
        ("ratio", "第二套读强度档"),
    ]
    c.box(653, 484, 717, 77, "#F5F7FB", 6)
    for tick in (-0.2, 0, 0.2, 0.4, 0.6):
        c.line(fx(tick), 177, fx(tick), 561, BORDER if tick else INK, 1 if tick else 1.6)
        c.label(fx(tick), 591, f"{tick:+.1f}" if tick else "0", 17, SLATE, 400, "middle", True)
    for j, (key, lbl) in enumerate(panels):
        yy = 214 + 77 * j
        c.label(665, yy + 7, lbl, 18, SLATE if key == "ratio" else INK, 500)
    for i, (group, _, color) in enumerate(groups):
        meta, z = load(group)
        xx = z["p__raw"].astype("d")
        delta = z["p__word"].astype("d") - xx
        res = (z["y"] > 1) - xx
        slope = 2 * np.dot(res, delta) / np.dot(res, res)
        bend = np.dot(delta, delta) / np.dot(res, res)
        a = np.linspace(0.0, 1.0, 201)
        v = 100 * (slope * a - bend * a * a)
        coords = " ".join(f"{x(j):.2f},{y(b):.2f}" for j, b in zip(a, v))
        c.parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3.6"/>')
        table = json.loads((src / (group + ".json")).read_text())["mixtures"]
        for j, (key, lbl) in enumerate(panels):
            v = table[key]
            mid = v["percent"]
            lo, hi = v["blocks"]["168"]["percent"]
            if key == "raw":
                assert np.isclose(mid, 100 * (slope * 0.25 - bend / 16))
                if i:
                    c.box(x(0.25) - 7, y(mid) - 7, 14, 14, color, 0, "white", 1.6)
                    c.label(x(0.25) - 14, y(mid) - 5, f"{mid:+.3f}", 18, color, 700, "end", True)
                else:
                    c.dot(x(0.25), y(mid), color, 8)
                    c.label(x(0.25) + 15, y(mid) + 28, f"{mid:+.3f}", 18, color, 700, "start", True)
            yy = 201 + 77 * j + 26 * i
            c.line(fx(lo), yy, fx(hi), yy, color, 2.6)
            for value in (lo, hi):
                c.line(fx(value), yy - 5, fx(value), yy + 5, color, 2)
            if i:
                c.box(fx(mid) - 6, yy - 6, 12, 12, color, 0, "white", 1.4)
            else:
                c.dot(fx(mid), yy, color, 7.5)
            c.label(1360, yy + 6, f"{mid:+.3f}", 18, color, 600, "end", True)
            if key != "ratio":
                assert letter["comparisons"][key]["passed_both"]
    c.label(1010, 622, "点为相对降损，横线为 95% 配对区间", 17, INK, 500, "middle")
    c.line(30, 642, 1370, 642)
    c.label(
        30,
        673,
        "预案固定了左图的 25% 和右图的前四项对照。其余权重只说明误差怎样变化。最后一行另比同样位数的专用波动码。",
        18,
        SLATE,
    )
    c.save("blend")


if __name__ == "__main__":
    atom()
    complement()
