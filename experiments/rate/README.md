# 公共消息位宽预算与双读者压缩选型

在《寻找市场的共同语言》实时预测与验证平台中，**Financial Tokenizer** 的核心工程价值之一是以极低通信成本承载多任务预测信息。本模块沿双读者架构系统评测 1 至 8 位共 188 种编码方案（三组累计 509,339 个交易对小时），量化不同位宽预算在波动越线与成交加速双任务上的率失真权衡。

[主要证据](位宽实证.md) · [选型规则](研究约定.md) · [看后两组之前的选择](旧年度选择.md) · [网页数据](snapshot/rate.json) · [所有宽度](snapshot/widths.csv)

本实验中 `P5` 对应 `project_parity_logistic`，它对 $W$ 网络离散化前的双任务预测执行同奇偶 5 位联合量化，原始 $W$ 作为独立参照。与原双读者实现中已有 11 个参照的[逐组复算](snapshot/agreement.csv)完全吻合（最大浮点差约 $2.1\times 10^{-12}$，`P5` 编号、有效读表与两端概率逐条一致，文件字节数一致）。

**核心设计选型**：在预锁定的四个候选方案中，5 位同奇偶方案 `P5` 在两批复验上均稳健达到保留线，成为窄带共享信道的推荐折中。通过相邻本地档截距平滑消除罕见档校准波动后，连续双精度方案 `C` 在三组取得最高精度，适合带宽充裕的部署环境；而允许独立双信道或按整字节传输时，可相应选择 `S22`、`S33` 或 `F44`。

## 无需行情的快速复核

在本目录运行 `python -B audit.py`（仅依赖 Python 标准库），即可从 603 行汇总验证 Brier 降损、月度合并、四种时间块 Holm 计算与网页字段，并现场解码[同年接收组的第一帧](snapshot/frame.json)。

以 2025 年 8 月 1 日 UTC 00:00 首帧为例：32 只交易对总计仅占 20 字节。第 17 只 VIC 与第 31 只 MAV 均收到编码 `9`（二进制 `01001`）：风险端取高三位得 `2`，成交端取低两位 `01` 并补回奇偶位 `0` 同样得 `2`；结合各自本地波动档（VIC 为 29、MAV 为 21），查表后越界概率分别为 35.41% 与 2.03%，生动体现了“行为词 + 本地上下文”的联合语义解释机制。当帧 UTC 01:05 结算时有 4 只越界、16 只加速（`P5` 概率和为 0.71 与 2.48，连续 `C` 为 0.73 与 2.44），用于校验发包与查表链路一致性。

## 端到端复算

置于项目 `field/rate/` 后从 `field/` 目录执行（默认缓存目录 `$QL_DATA` 为 `~/.cache/quantllm`，需预先就绪三组在 `$QL_DATA/field/dispatch/<group>/` 的 12 个月度 NPZ 与汇总表）：

```bash
python -B experiments/rate/run.py client
python -B experiments/rate/run.py cohort
python -B experiments/rate/run.py early
python -B experiments/rate/run.py report
```

也可执行 `python -B experiments/rate/run.py all` 串行跑通全部流程（约 0.75 GiB 缓存，单进程峰值内存约 485 MiB，独立输出至 `$QL_DATA/field/lab_refs_rate/`）。单折字节级回放校验命令如下（仅依赖 NumPy 与 SciPy）：

```bash
python -B experiments/rate/replay.py "${QL_DATA:-$HOME/.cache/quantllm}/field/lab_refs_rate/cohort/2025-08"
```

## 证据索引

| 想核对的问题 | 记录 | 代码入口 |
|---|---|---|
| 每组每月能结算多少 | [覆盖与回放误差](snapshot/coverage.csv)、[完整资产与等权重](snapshot/availability.csv) | [data](data.py)、[availability](availability.py) |
| 1 到 8 位如何造词 | [全部分数](snapshot/widths.csv)、[旧年度选择](snapshot/rule.json) | [channels](channels.py)、[source_fit](source_fit.py) |
| 质量筛选能否跨时段成立 | [间隔](snapshot/intervals.csv)、[逐月](snapshot/months.csv)、[十项判定](snapshot/decisions.csv)、[去掉一只](snapshot/omissions.csv) | [study](study.py)、[decision](decision.py) |
| 每小时各看三只 | [每百小时多命中多少](snapshot/reviews.csv) | [evaluate](evaluate.py)、[diagnostics](diagnostics.py) |
| 校准平滑与尾部诊断 | [十格](snapshot/bins.csv)、[低频档](snapshot/sparse.csv)、[截尾](snapshot/clipping.csv)、[平滑](snapshot/smooth.csv) | [tails](tails.py)、[mechanism](mechanism.py)、[smoothing](smoothing.py) |
| 成本与发布效率 | [文件精度](snapshot/precision.csv)、[发布临界点](snapshot/breakeven.csv)、[拟合耗时](snapshot/times.csv)、[单帧时延](snapshot/latency.csv) | [precision](precision.py)、[latency](latency.py) |

[方法与复算细节](方法与复算.md)详列计分单位、假设族与文献对照。前端网页直接读取约 59 KB 的 [rate.json](snapshot/rate.json)，通过 `python -B experiments/rate/export.py --out 目标目录` 可重新导出。
