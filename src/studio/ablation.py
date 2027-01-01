"""Plot the paired downstream comparison, reading unrounded saved scores."""

from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from studio.figures import Chart, ROOT, SLATE, INK, BORDER, GRID, BLUE, TEAL, RUST
from studio.boundary import mark

PANELS = [
    ("late", "年度 A", BLUE),
    ("first", "年度 B", TEAL),
    ("summer", "固定 7 月版，跨市场四个月", RUST),
]

ROWS = [
    ("W/T0", "给基础序列加一个词", "强度、节奏、位移", "加 W"),
    ("W/C", "同样五位，换掉手工码", "改价与成交加速 C", "换 W"),
    ("W/R", "同样五位，换掉专用码", "相对波动档 R", "换 W"),
    ("XW/X", "拼到完整连续特征上", "64 项连续特征 X", "加 W"),
    ("M/M0", "两份预测各自算完再合并", "第二份读基础序列", "加 W"),
]


def point(n):
    return f"{n:+.2f}".replace("-", "−")


def dot(canvas, x, y, color, panel):
    if panel < 2:
        mark(canvas, x, y, color, panel, 6)
        return
    line = f"M{x:g} {y - 9:g} l9 9 -9 9 -9 -9 Z"
    canvas.parts.append(f'<path d="{line}" fill="{color}" stroke="white" stroke-width="1.7"/>')


def draw():
    annual = json.loads((ROOT / "experiments/alphabet/scores/report.json").read_text())
    fixed = json.loads((ROOT / "experiments/alphabet/summer/report.json").read_text())
    panels = {**annual["groups"], **fixed["groups"]}
    c = Chart(
        1360,
        840,
        "同一枚行为词，交给谁最有用？",
        "三批市场中，给基础序列补词与替换手工码都降低越线概率误差。"
        "已有连续输入时直接拼入编号反而退步。专用波动档和两份预测的比较随样本变化。",
    )
    c.label(32, 47, "同一枚行为词，交给谁最有用？", 32, INK, 680)
    c.label(1327, 45, "一小时波动越线   /   Brier 降幅（%）", 22, SLATE, 500, "end")
    for x, i in zip([43, 217, 395], range(3)):
        key, name, color = PANELS[i]
        dot(c, x, 87, color, i)
        c.label(x + 19, 94, name, 20, color, 590)
    c.label(1327, 93, "同一整点配对，线段表示 95% 区间", 19, SLATE, 420, "end")
    c.line(32, 117, 1328, 117, BORDER, 1.35)
    origin_y, gap = 180, 113
    axis = lambda x: 559 + x * 92
    c.label(33, 153, "读者已经知道什么", 19, SLATE, 550)
    c.label(1101, 153, "降幅", 19, SLATE, 550, "end")
    c.label(1325, 153, "95% 配对区间", 19, SLATE, 550, "end")
    for i in range(5):
        if i % 2 == 1:
            c.box(24, origin_y - 12 + i * gap, 1312, gap, "#F6F9FC")
    for n in range(-2, 6):
        x = axis(n)
        c.line(
            x,
            168,
            x,
            731,
            "#8795AE" if n == 0 else GRID,
            1.8 if n == 0 else 1,
            "none" if n == 0 else "4 5",
        )
        c.label(
            x,
            153,
            "0" if not n else f"{n:+}".replace("-", "−"),
            18,
            INK if not n else SLATE,
            590 if not n else 450,
            "middle",
        )
    for row, (pair, title, base, change) in enumerate(ROWS):
        center = origin_y + row * gap + 44
        c.label(34, center - 6, title, 22, INK, 610)
        c.label(34, center + 26, base, 19, SLATE)
        c.line(209, center + 19, 239, center + 19, SLATE, 1.7)
        c.line(232, center + 13, 239, center + 19, SLATE, 1.7)
        c.line(232, center + 25, 239, center + 19, SLATE, 1.7)
        c.box(250, center + 2, 73, 34, "#E6EDFF", 6)
        c.label(286, center + 26, change, 19, BLUE, 630, "middle")
        for i, (group, _, color) in enumerate(PANELS):
            r = panels[group]["pairs"][pair]
            v = r["percent"]
            a, b = r["ci"]
            assert -2 < a <= b < 5
            y = center + (i - 1) * 32
            c.line(axis(a), y, axis(b), y, color, 3)
            for endpoint in [axis(a), axis(b)]:
                c.line(endpoint, y - 5, endpoint, y + 5, color, 2)
            dot(c, axis(v), y, color, i)
            c.label(1100, y + 7, point(v), 20, color, 650, "end", True)
            c.label(1326, y + 7, f"[{point(a)}, {point(b)}]", 19, INK, 420, "end", True)
    c.line(32, 735, 1328, 735, BORDER, 1.4)
    c.label(
        32,
        771,
        "零线右侧表示误差降低。最后一组保持连续模型占 75%，只改变另一份占 25% 的预测。",
        20,
        INK,
        510,
    )
    c.label(
        32, 808, "每批按连续七天重抽 6,000 次。图中为单项区间，正文另按计划校正 11 项比较。", 18, SLATE
    )
    c.save("ablation")


if __name__ == "__main__":
    draw()
