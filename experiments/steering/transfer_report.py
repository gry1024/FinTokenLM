"""Read an already-scored transfer panel. All denominators and verdicts follow 迁移预设.md."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np


def load(root, name):
    with (root / (name + ".csv")).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


NAMES = {"local": "新交易对自己", "cross": "跨币接收"}
KEYS = ["none", "J32", "W", "D5", "Grid"]
WITHOUT = {"local": "仅 R", "cross": "仅 X"}


def read(root):
    primary, scores, checks, markets, months = (
        load(root, key) for key in ("primary", "scores", "comparisons", "markets", "months")
    )
    with np.load(root / "paired.npz", allow_pickle=False) as z:
        packet = dict(z)
    result = {
        "primary": {(k["role"], k["question"]): k for k in primary},
        "scores": {(k["role"], k["key"]): k for k in scores},
        "checks": {(k["role"], k["ref"]): k for k in checks},
        "markets": {r: [k for k in markets if k["role"] == r] for r in NAMES},
        "months": {r: [k for k in months if k["role"] == r] for r in NAMES},
        "stream": packet,
        "changes": load(root, "changes") if (root / "changes.csv").exists() else [],
    }
    return result


def stats(out):
    panel = out["stream"]
    denominators = {v["asset"]: int(v["n"]) for v in out["markets"]["cross"]}
    active = {k: n for k, n in denominators.items() if n}
    n = int(panel["n"].sum())
    for r in NAMES:
        assert {v["asset"]: int(v["n"]) for v in out["markets"][r]} == denominators
        assert sum(int(v["n"]) for v in out["months"][r]) == sum(active.values()) == n
        for k in KEYS:
            score = out["scores"][r, k]
            denoms = [m for m in out["markets"][r] if int(m["n"])]
            by_market = np.mean([float(m[k]) / int(m["n"]) for m in denoms])
            brier = panel[r][:, panel["keys"].tolist().index(k)].sum() / n
            assert abs(brier - float(score["brier"])) < 1e-11
            assert abs(by_market - float(score["equal_brier"])) < 1e-11
    return dict(
        total=len(denominators),
        n=n,
        active=len(active),
        zero=[k for k, v in denominators.items() if not v],
        partial=sum(v < len(panel["t"]) for v in active.values()),
        origins=len(panel["t"]),
        events=int(panel["events"].sum()),
    )


def omission(out, role, key):
    rows = [v for v in out["markets"][role] if int(v["n"])]
    j = sum(float(v["J32"]) for v in rows)
    b = sum(float(v[key]) for v in rows)
    gain = [100 * (1 - (j - float(v["J32"])) / (b - float(v[key]))) for v in rows]
    return f"{min(gain):+.3f}% 至 {max(gain):+.3f}%"


def generate(out):
    s = stats(out)
    lines = []
    write = lines.append
    gone = "、".join(s["zero"]) or "无"
    write("# 换一批交易对，同一个词还能预警吗\n")
    write(
        "**跨币有小幅增量。** 原来只看自己行情的交易对，拿到另外 16 个交易对发来的 10 个字节，"
        "越线概率的平方误差平均下降 0.584%。若只管跨币提醒，直接发送方向的 D5 更简单，点估计也更好。"
        "J32 的用途是让同一个五位词也能被本地读取。两项都保住约 85% 的专用方案增量，但统计上都没能确认达到八成。\n"
    )
    write(
        f"2025 年 8 月到 2026 年 7 月，原先锁定的 {s['total']} 个交易对中有 {s['active']} 个可以评价，"
        f"其中 {s['partial']} 个只有部分时段可用。完全没有可评分预测的交易对为 {gone}。"
        f"每个交易对至多有 {s['origins']:,} 个可结算整点，两种用途各有 {s['n']:,} 条配对预报，"
        f"实测越线 {s['events']:,} 次。这两个交易对在评分开始前就已停止提供数据，仍留在清单中，不计入均值或胜负。\n"
    )
    write(
        "接收者全换，原 16 个发送者、月份、教师、校准和 10 字节消息保持原样。"
        "跨币读者已看过自己的连续预报 X，另收 16 个发送者的同一帧。"
        "本地读者只知道前一小时波动档 R，再读自己编码出的词。"
        "两种用途共用码本。新交易对在两种场景下读到的是不同来源的词。\n"
    )
    write("## 预定的四个问题\n")
    write("| 读者 | 检验 | 观察到的增量或保留率 | Brier 差 × 10⁶ [95% 区间] | 单侧 Holm p | 通过 |")
    write("|---|---|---:|---:|---:|:---:|")
    for role in ("cross", "local"):
        for question in ("positive", "retained80"):
            row = out["primary"][role, question]
            ref = "D5" if role == "cross" else "W"
            positive = question == "positive"
            task = f"优于{WITHOUT[role]} 的基准" if positive else f"保留 {ref} 增量的八成"
            value = (
                f"{float(out['scores'][role, 'J32']['gain']):+.3f}%"
                if positive
                else (f"{float(row['retained']):.2f}%" if row["retained"] else "不可定义")
            )
            margin, left, right = (1e6 * float(row[k]) for k in ("margin", "low", "high"))
            yes = "是" if int(row["pass"]) else "否"
            write(
                f"| {NAMES[role]} | {task} | {value} | {margin:+.2f} [{left:+.2f}, {right:+.2f}] | {float(row['holm']):.4f} | {yes} |"
            )
    write(
        "\n有无增量用无号损失减 J32 损失。八成检验用 0.2 倍无号损失加 0.8 倍参照损失，再减 J32 损失。"
        "按 UTC 截面取 168 小时循环块，重抽 6,000 次。双侧区间为逐项百分位值，"
        "四项判断统一采用校正后的单侧 p。未过八成不等于没有改进。\n"
    )
    write("## 报警会怎样变\n")
    write(
        "在 20% 提醒线上，跨币接收者全年多抓 70 次、净增 10 次误报。只报净数会低估变化，"
        "原先判断正确的 103 次提醒也被撤销了。本地读者则少抓 83 次、少误报 1,385 次。"
        "概率误差改善，不保证固定门槛下命中数增加。\n"
    )
    if out["changes"]:
        write(
            "| 20% 提醒线 | 对照 | 新增 / 丢失命中 | 净命中 [95% 区间] | 新增 / 撤销误报 | 净误报 [95% 区间] |"
        )
        write("|---|---|---:|---:|---:|---:|")
        for d in out["changes"]:
            role, k = d["role"], d["control"]
            if int(d["threshold"]) != 20 or k not in ("none", "W", "D5"):
                continue
            name = WITHOUT[role] if k == "none" else k
            write(
                f"| {NAMES[role]} | {name} | {d['hits_added']} / {d['hits_lost']} | "
                f"{int(d['hits']):+d} [{float(d['hit_low']):+.1f}, {float(d['hit_high']):+.1f}] | "
                f"{d['fp_added']} / {d['fp_removed']} | {int(d['fp']):+d} [{float(d['fp_low']):+.1f}, {float(d['fp_high']):+.1f}] |"
            )
        write(
            "\n这张表是对预定门槛的事后拆解。用同一组时间块重抽，折合为相同年度预报总数。"
            "逐项区间未经多重校正。[10% 与 20% 全部读数](changes.csv) · [逐时改动](changes.npz)\n"
        )
    write(
        "**低估问题仍在。** 实测 14,002 次越线。把跨币读者全年预报概率加起来，原模型 X 预计 12,295 次，"
        "加入 J32 后预计 12,348 次，仍少约 1,654 次。这里的增量不足以替代上线前的概率校准。\n"
    )
    write("## 相同 5 位与不同用法\n")
    write("| 用途 | 编码 | Brier | 比无词降幅 | 逐币等权降幅 | 20% 命中 | 20% 误报 |")
    write("|---|---|---:|---:|---:|---:|---:|")
    for role in ("cross", "local"):
        for key in KEYS:
            a = out["scores"][role, key]
            ns = key if key != "none" else WITHOUT[role]
            write(
                f"| {NAMES[role]} | {ns} | {float(a['brier']):.7f} | {float(a['gain']):+.3f}% | "
                f"{float(a['equal_gain']):+.3f}% | {int(a['20_tp']):,} | {int(a['20_fp']):,} |"
            )
    write(
        "\n下表直接换掉编码。正号表示 J32 降低 Brier。D5 直接编码历史位移，J32 只量化 66 维条件分布。"
        "相同的是传输位数。W 和 Grid 也用 5 位。每列胜数只统计有样本的月份或交易对，"
        "下表双侧 p 未经多重校正，只用于解释。\n"
    )
    write("| J32 用途 | 对照 | 相对降幅 [95% 区间] | p | 月份胜数 | 交易对胜数 |")
    write("|---|---|---:|---:|---:|---:|")
    for role in ("cross", "local"):
        for key in ("none", "D5", "W", "Grid"):
            a = out["checks"][role, key]
            label = key if key != "none" else WITHOUT[role]
            months = [z for z in out["months"][role] if int(z["n"])]
            wins = sum(float(z["J32"]) < float(z[key]) for z in months)
            write(
                f"| {NAMES[role]} | {label} | {float(a['gain']):+.3f}% [{float(a['low']):+.3f}, {float(a['high']):+.3f}] | "
                f"{float(a['exploratory_p']):.4f} | {wins}/{len(months)} | {a['wins']}/{a['markets']} |"
            )
    write(
        "\nJ32 跨币对 D5 的区间略低于零，双侧 p 为 0.0532。上表区间按相对降幅取百分位，"
        "p 按中心化的绝对均损差计算。两者并非同一个检验的反演，接近边界会有差异。这里不声称两者有显著胜负或等效。\n"
    )
    write(
        f"逐一拿掉任一有样本的交易对，跨币 J32 相对 X 的降幅在 {omission(out, 'cross', 'none')}，"
        f"相对 D5 在 {omission(out, 'cross', 'D5')}。仅 GNS 一只在跨币场景中不如 X。"
        f"本地相对 R 的降幅在 {omission(out, 'local', 'none')}，仅 IO 一只不如 R。\n"
    )
    write(
        "独立性限于接收交易对。旧试验和新试验共享同一年的共同冲击。"
        "只比较概率与报警变化，不能从这里推出净交易收益，或者折算出部署节省了多少钱。"
    )
    write(
        "\n[预设](../../迁移预设.md) · [四项检验](primary.csv) · [同成本对照](comparisons.csv) · "
        "[预警](scores.csv) · [月份](months.csv) · [交易对](markets.csv) · [配对整点损失](paired.npz)"
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("python -B transfer_report.py results/transfer")
    root = Path(sys.argv[1])
    md = generate(read(root))
    (root / "README.md").write_text(md, encoding="utf-8")
    print(md)
