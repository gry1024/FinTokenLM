"""Generate a human-readable field notebook from the same snapshot as the local UI."""

from __future__ import annotations
import base64
from pathlib import Path
import csv
import json
from datetime import datetime, timezone
import gzip
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FWD = ROOT / "data/results/forward"
STUDIES = {
    "live_language": "行为语言模型 A",
    "live_fusion": "两份意见 A",
    "live": "误差分组 A",
    "live_r8": "八词校正 A",
    "live_context": "条件查表 A",
    "pair_context": "条件查表 B",
    "live_changes": "变化词 A",
    "pair_changes": "变化词 B",
    "live_desk": "同一报文两种读法 A",
    "pair_desk": "同一报文两种读法 B",
    "pair": "跨币广播 B",
    "pair_network": "整点跨币传输 B",
}
UTC = timezone.utc


def utc(t):
    return datetime.fromtimestamp(t, UTC).strftime("%m-%d %H:%M")


def probabilities(rows, k):
    return np.array([float(r[k]) for r in rows])


def market_rows():
    with gzip.open(FWD / "live_language.csv.gz", "rt") as f:
        return [r for r in csv.DictReader(f) if r["above"] and r["non_overlapping_hour"] == "1"]


def cells(y, p):
    a = p >= 0.2
    return f"{np.mean((p - y) ** 2):.6f} | {p.sum():.2f} | {a.sum()} | {(a & y).sum()} | {(a & ~y).sum()} | {(~a & y).sum()}"


def ranges(times):
    intervals = []
    for t in sorted(times):
        if intervals and t == intervals[-1][-1] + 300:
            intervals[-1].append(t)
        else:
            intervals.append([t])
    return "、".join(utc(a[0]) + (" 至 " + utc(a[-1]) if len(a) > 1 else "") for a in intervals) or "无"


def main():
    path = ROOT / "site/data/ledger/index.js"
    text = path.read_text().strip().split("=", 1)[1].rstrip(";")
    data = json.loads(gzip.decompress(base64.b64decode(json.loads(text))))
    records = data["trials"]
    cutoff = data["until"]
    rows = market_rows()
    group = records["live_language"]
    y = probabilities(rows, "above").astype(bool)
    keys = ["word", "base", "raw", "raw_word", "candle", "word_ar", "base_ar"]
    names = [
        "直接读 IPD 加 W",
        "直接读 IPD 去词",
        "直接读 X",
        "直接读 X 加 W",
        "分钟 K 线",
        "自回归加 W",
        "自回归去词",
    ]
    lines = []
    put = lines.append
    put("# 把预测写在行情之前\n")
    put(
        "本页与[前瞻核验](../index.html#audit)使用同一批记录。截点为 "
        + datetime.fromtimestamp(cutoff, UTC).strftime("%Y-%m-%d %H:%M:%S")
        + " UTC。网页显示北京时间。所有预测均为本地研究记录，没有下单。\n"
    )
    put("## 先看实际发出了多少\n")
    put(
        f"行为语言模型的观察计划有 {group['main_plan']} 个整点。截至本次截取，有 **{group['main_mature']} 个整点**在目标开始前留下预报并完成结算。"
        f"每个整点同时观察 16 个市场，共 {len(rows)} 个市场小时，发生 {int(y.sum())} 次越线。即便同一小时有 16 行，也可能只经历了一次共同冲击。\n"
    )
    put(
        "每次 t 收盘后只读已闭合的成交。先把输入、预测和上游摘要写入文件，再向交易所查询时间，记入回执。"
        "必须在 t+5 分钟之前完成，t+65 分钟后从真实交易计算实际波动。错过起报就留空，已经提前发出的预报可在恢复连接后补取真实结局。"
        "文件指纹可以核对内容，无法替代可信第三方的时间证明。\n"
    )
    put("| 模型 | Brier ↓ | 概率之和 | 核查 | 命中 | 误报 | 漏掉 |\n|---|---:|---:|---:|---:|---:|---:|")
    for key, title in zip(keys, names):
        put(f"| {title} | {cells(y, probabilities(rows, 'p_' + key))} |")
    put(
        "\n核查线固定为 20%。概率之和是模型预期的事件个数，可以和实际总数相比较。下面每行代表同一段行情，"
        "不把一次冲击在不同币种的反应当成独立的日期。\n"
    )
    put(
        "| 起报 UTC | 实际越线 / 16 | 加 W 的 Brier | 去词 | 连续 X | 分钟 K 线 |\n|---|---:|---:|---:|---:|---:|"
    )
    for t in sorted(set(r["origin_utc"] for r in rows)):
        own = [r for r in rows if r["origin_utc"] == t]
        hit = probabilities(own, "above")
        vals = [
            np.mean((hit - probabilities(own, "p_" + k)) ** 2) for k in ("word", "base", "raw", "candle")
        ]
        put(f"| {t[5:]} | {int(hit.sum())} | " + " | ".join(f"{v:.6f}" for v in vals) + " |")
    put(
        "\n**这段前瞻能核实执行过程，长度不足以验证年度优势。** 电脑休眠和网络超时造成缺口，缺失时段的行情未必与成功起报时相似。"
        "每五分钟刷新有利于及时跟踪，但与上一轮共享 55 分钟的目标窗口，不能用来扩充整点样本。"
        "[原始起报约定](续写前瞻.md) · [逐条 CSV](../results/forward/live_language.csv.gz) · [模型与时间清单](../live/language/spec.json)\n"
    )
    put("## 后加入的两套模型组合\n")
    mix = json.loads((ROOT / "experiments/prior/field/scores.json").read_text())
    cover = mix["coverage"]
    put(
        f"在 1 月 1 日 04:05 至 06:00 UTC 的 {cover['plan']} 轮中，分别写入连续模型 X、行为模型 T、去词对照 T₀ 以及 75/25 组合。"
        f"共 {cover['sealed']} 轮及时写入，{cover['settled']} 轮已结算。只计算这一独立回执覆盖的部分。"
        "早先 ATOM 等页面按相同公式即时计算的数值不追记为提前发出的组合。\n"
    )
    if mix["hour"]["n"]:
        h = mix["hour"]
        put(f"整点共 {h['n']} 个市场小时，有 {h['events']} 次越线。\n")
        put("| 预报 | Brier ↓ | 核查 | 命中 | 误报 | 漏掉 |\n|---|---:|---:|---:|---:|---:|")
        for key, title in [
            ("quarter", "¾ X + ¼ T"),
            ("raw", "X"),
            ("no_word", "¾ X + ¼ T₀"),
            ("historical", "¾ X + ¼ 形态"),
            ("word", "T"),
        ]:
            r = h["models"][key]
            put(
                f"| {title} | {r['brier']:.6f} | {r['checks']} | {r['caught']} | {r['false']} | {r['missed']} |"
            )
        put("")
    put(
        "[单独写下的规则](../prior/现场约定.md) · [网页切换两套预报](../index.html#audit?trial=fusion) · [时间与概率表](../prior/field/) · [逐项结果](../prior/field/scores.json)\n"
    )
    put("## 可以逐个时点核对的覆盖表\n")
    put(
        "A、B 各有 16 个市场。同一市场可能同时由不同实验读入。计划栏包括整段安排；及时包含已结算与尚待结算。"
        "缺报是到截止时间仍缺少有效预报的轮次，包括迟报，不含尚未到达的时间。各行复用输入，不能相加当成独立样本。\n".replace(
            "；", "。"
        )
    )
    put("| 实验 | 计划 | 及时 | 已结算 | 缺报 | 已结算整点 / 计划整点 |\n|---|---:|---:|---:|---:|---:|")
    for k, title in STUDIES.items():
        r = records[k]
        missed = sum(len(r["status"].get(b, [])) for b in ("absent", "late", "invalid", "missing"))
        path = "desk" if k.endswith("_desk") else k
        put(
            f"| [{title}](../results/forward/{path}.csv.gz) | {r['plan']} | {r['sealed']} | {r['settled']} | {missed} | {r['main_mature']} / {r['main_plan']} |"
        )
    put(
        "\n行为模型缺失的五分钟起报时点，区间包含首尾，单位 UTC。\n\n"
        + ranges(group["status"].get("absent", []) + group["status"].get("late", []))
        + "。\n"
    )
    put("## 自己核对一张\n")
    put(
        "打开 [ASTR 本机工作台](../index.html#live?archived=ASTR)。在 [首张预报原件](../samples/receipts/ASTR-issued.json) 中还没有真实结局。"
        "在[同一轮结算后导出](../samples/receipts/ASTR-1798726500.json)里可以找回相同的截止、预测和后来取得的真实交易。"
        "这三张是独立操作工作台保存的演示记录，不叠加到上面的 16 个市场。\n"
    )
    put("在项目根目录按[复现路线](复现路线.md)装好运行依赖后，可直接在本地重算。\n")
    put(
        "```bash\npython studio/report.py samples/receipts/ASTR-1798726500.json --predict\n"
        f"python prior/judge.py --until {cutoff}\n```\n"
    )
    (ROOT / "docs/现场记录.md").write_text("\n".join(lines), encoding="utf8")
    print(len(rows), int(y.sum()), cover["sealed"], cover["settled"])


if __name__ == "__main__":
    main()
