"""Create human-readable score tables from a previously calculated summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = {
    "har": "三尺度 log-HAR 残差法",
    "logit": "三尺度 logit",
    "logit+w1": "三尺度 logit + W",
    "linear": "24 项手工量 logit",
    "rv": "五尺度波动和时钟树",
    "tree": "手工树",
    "tree+w1": "手工树 + W",
    "tree+shape1": "手工树 + shape",
    "tree+vol1": "手工树 + vol",
    "tree+h1": "手工树 + H",
    "tree+w3": "手工树 + 三 W",
    "tree+shape3": "手工树 + 三 shape",
    "tree+vol3": "手工树 + 三 vol",
    "tree+h3": "手工树 + 三 H",
    "tree+bag3": "手工树 + 三 W 去序",
    "x1": "末 X 树",
    "x1+w1": "末 X 树 + W",
    "x3": "三 X 树",
    "x3+w3": "三 X 树 + 三 W",
    "ipd": "V1 IPD",
    "ipdw": "V1 IPD + W",
    "x": "V1 X",
    "xw": "V1 X + W",
    "shape": "V1 IPD + shape",
    "soft": "V1 IPD + 连续编码",
    "candle": "V1 分钟线",
}
GROUP = {"client": "旧组", "cohort": "同期新组", "early": "早年新组", "transfer": "迁移组"}


def estimate(s):
    low, high = s["ci"]
    return f"{s['brier']:.6f} [{low:.6f}, {high:.6f}]"


def gain(s):
    a = s["absolute"] * 1e6
    low, high = s["ci"]
    return f"{a:+.0f} [{low * 1e6:+.0f}, {high * 1e6:+.0f}]"


def row(cells):
    return "| " + " | ".join(cells) + " |"


def render(data):
    panels = list(data)
    left = data[panels[0]]
    out = [
        "# 低成本基线的完整对照",
        "",
        "同一列使用完全相同的市场小时。分数越低越好。区间为所有市场同步、相邻两个月一块的 95% 重抽区间。",
        "",
        "## 越线 Brier",
        "",
    ]
    out.append(row(["方法", *[GROUP[g] for g in panels]]))
    out.append(row(["---", *["---:"] * len(panels)]))
    out.append(row(["可计分市场小时", *[f"{data[g]['n']:,}" for g in panels]]))
    out.append(row(["越线数", *[f"{data[g]['hits']:,}" for g in panels]]))
    for k, title in NAME.items():
        if all(k in v["models"] for v in data.values()):
            out.append(row([title, *[estimate(v["models"][k]) for v in data.values()]]))
    out.extend(
        [
            "",
            "## 同一市场小时上的分数差",
            "",
            "基准减候选，正数表示候选更好。单位为 Brier 的百万分之一。前两行是主问题，其他各行用于判断差异来自什么。",
            "",
            row(["候选", "基准", *[GROUP[g] for g in panels]]),
            row(["---", "---", *["---:"] * len(panels)]),
        ]
    )
    for k, v in left["pairs"].items():
        if all(k in each["pairs"] for each in data.values()):
            out.append(
                row(
                    [
                        NAME[v["model"]],
                        NAME[v["ref"]],
                        *[gain(each["pairs"][k]) for each in data.values()],
                    ]
                )
            )
    out.extend(
        [
            "",
            "## 两个主问题的稳定性",
            "",
            "胜月为该月总体 Brier 较低的月数。下列区间仍以百万分之一为单位。最后一列对同期新组和早年新组共四项翻号检验作 Holm 校正。迁移组两项另算。",
            "",
            row(
                [
                    "面板",
                    "候选",
                    "基准",
                    "胜月",
                    "剔除任一月后的范围",
                    "按周抽块 95% 区间",
                    "单侧 p",
                    "校正后 p",
                ]
            ),
            row(["---", "---", "---", "---:", "---:", "---:", "---:", "---:"]),
        ]
    )
    for g, v in data.items():
        for k in ["tree+w1|tree", "tree+w3|tree+w1"]:
            s = v["pairs"][k]

            def interval(z):
                return f"{z[0] * 1e6:+.0f} 至 {z[1] * 1e6:+.0f}"

            adjusted = f"{s['holm']:.4f}" if "holm" in s else "—"
            out.append(
                row(
                    [
                        GROUP[g],
                        NAME[s["model"]],
                        NAME[s["ref"]],
                        str(s["months_won"]),
                        interval(s["loo"]),
                        interval(s["week"]),
                        f"{s['p']:.4f}",
                        adjusted,
                    ]
                )
            )
    out.extend(
        [
            "",
            "主问题为单个 W 相对手工树，以及额外两个早词相对已有末词。三 W 去序仅对两个早词按编号重排，最后一个保持原位。各月使用当月训练的编号。",
            "",
        ]
    )
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="summary.json")
    args = parser.parse_args()
    data = json.loads((HERE / args.source).read_text())
    if "transfer" in data:
        from summary import holm, MAIN

        tests = [data["transfer"]["pairs"][a + "|" + b] for a, b in MAIN]
        for test, adjusted in zip(tests, holm([x["p"] for x in tests])):
            test["holm"] = float(adjusted)
    (HERE / "完整对照.md").write_text(render(data), encoding="utf-8")
