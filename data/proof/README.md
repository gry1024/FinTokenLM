# 逐小时预报数据的离线复算说明

将 `read.py` 与 `data/` 目录置于同一路径下，安装 NumPy 即可离线复算核心结论。以下命令均在项目根目录运行（若已处于本目录内，可省略 `data/proof/` 前缀）：

```bash
python data/proof/read.py
python data/proof/read.py cohort --csv sample.csv --sample 12
python data/proof/read.py early --csv early.csv
```

第一条命令依次打印两次主要复验的六项判据及各组按市场小时配对的统计结果；第二条以固定种子 748 不放回抽样十二条记录（可附加 `--asset DEXE` 筛选特定资产）；第三条导出整组数据。在导出的 CSV（时间戳为 UTC）中，对 `(p__word − event)²` 和 `(p__base − event)²` 各自求均值，即可核对行为词模型与去词基准的 Brier 分数。

## 核心指标概览

| 接收市场 | 市场小时 | 加 W 相对去词降损 | 加 W 相对连续输入降损 | 过去一小时已超线时，自回归加 W 相对去词的波动 CRPS 降损 |
|---|---:|---:|---:|---:|
| 换市场 cohort，初始 32 个 | 255,820 | +3.185% | −1.213% | +10.609% |
| 早一年 early，初始 16 个 | 113,551 | +1.589% | −1.581% | +8.026% |
| 原年度 client，16 个 | 139,968 | +3.099% | −1.423% | +9.325% |
| 12 月 blind，16 个 | 11,104 | +0.539% | −1.362% | +2.289% |

前两列降损比较的是直接输出的越线概率，第三列比较自回归生成分布（按起报前的状态分组），正值均表示损失降低。**在两批主要复验样本中，仅传递紧凑 I/P/D 时补充 W 均带来显著改善（+3.185% 和 +1.589%）；** 当系统具备完整连续成交输入时，单用连续模型精度更高，直接进行特征级硬拼接（检验 B）则会因表征冗余导致误差上升（−0.928% 和 −1.385%），因此生产架构推荐采用独立的概率级融合方案。

以 cohort 组为例，在 20% 告警阈值下由去词版切换为带词版，可减少 213 次核查，新捕获 500 个越线小时，同时漏掉 482 个原本命中的小时。若假定每次核查成本为 1、每次漏报损失为 10 且及时核查可避免一半损失，则净省 213 + 5 × (500 − 482) = 303 个核查等值；若改为与连续模型对比，W 反而多耗费 262 个等值单位。上述测算采用统一的参数化成本模型（按市场小时计），用于不同模型间的横向决策价值对比。

## 检验设定与数据范围

- **样本分组**：主要复验组为 cohort（2025 年 8 月至 2026 年 7 月）与 early（2024 年 8 月至 2025 年 7 月）；client 与 cohort 日期重合；blind 为 2026 年 12 月的 694 个起报整点。四组各自独立评分，构成完整的跨市场、跨年份历史回放基准。
- **窗口与标签**：整点 t 仅使用已结束的历史行情，观察区间 [t+5 分钟, t+65 分钟) 的实际波动与市场警戒线之比严格大于 1 记为事件；t 前一小时按同口径严格大于 1 的样本归入高波动组。每行对应一个已结算的市场小时，保留中途中断前可结算的记录，末轮未结算或跨月空缺不予填补。
- **分块重抽与多重校正**：各组将同一小时的所有市场打包（补齐缺失的日历小时并赋零权重），循环抽取 168 小时连续块 6,000 次，计算 95% 分位置信区间。p 值通过对绝对均值差中心化后双侧计数得到。A 至 D 检验各取两组中较大的 p 值做四项 Holm 校正，Cq、Dq 另做两项 Holm 校正；判定优势需满足两组方向一致、置信区间均不包含零，且校正后 p < 0.05。完整规范见[复验方案](../../docs/复验方案.md)。
- **状态分组补充检验**：各组另行计算高波动 CRPS 及高波动与常态绝对降损之差，共用同一重抽日历并做两项 Holm 校正。在样本规模较小的辅助组（原年度 client 与 12 月 blind）中，高波动比较未达到两项校正阈值，详见[冲击后的预测](../../docs/冲击后的预测.md)。
- **轻量化交付范围**：数据包内置逐行概率、真实波动、状态标记及逐行原始损失，支持直接离线重算 Brier、告警统计、参数化成本及各类均值、配对差与置信区间，兼顾便携性与核心结论的完全可核验性（完整 384 条续写路径、逐笔成交与模型重训数据位于完整研究缓存）。

## 附加命令

```bash
python data/proof/read.py --json > report.json
python data/proof/read.py cohort --block 72
python data/proof/read.py --check
```

`--block` 参数亦可设为 24 用于敏感性分析。第三条命令在完成全部计算后读取 [results/panels](../results/panels/) 进行校验（需完整项目目录）。交付前已核对 3,381 个字段，最大绝对偏差为 4.44 × 10⁻¹⁴，出现在 client 组的一项月度尾部降损指标上。独立读取数据可调用 `meta, columns = load("cohort")`；如需自原工程逐月中间文件重新导出，须在研究环境及既有缓存下运行 `python data/proof/build.py`。

## 数据文件结构与字段说明

每个数据文件仅执行 `globalThis.QData["observations/组名"]` 的 JSON 对象赋值，Python 脚本直接解析等号右侧而无需执行 JS。顶层包含 `group, n, hours, months, assets, columns`，记录按 `t` 升序、同一 `t` 下按资产下标升序排列，已剔除无结局行，故不同时刻的资产数量未必相等。每列格式为 `{dtype, bytes}`，其中 `bytes` 为小端连续数组经 gzip 压缩后的 base64 字符串。布尔事件与高波动标记由读取端重新计算，文件完整性可通过 [data.sha256](data.sha256) 校验。

| 字段 | 含义 |
|---|---|
| t、asset | UTC 整点秒 uint32、assets 中从零开始的下标 uint8 |
| y、previous | 未来考核小时、起报前一小时的实际波动相对警戒线的比率。12 月原精度 float64，其余 float32 |
| p__ 加名称 | 一小时直接越线概率。word、base、raw、raw_word、soft、shape、candle 分别为带词、去词、连续、连续加词、量化前概率、形态、分钟 K 线。vol、risk、ratio 为波动、越线、相对强度专用码 |
| 复验另加 p__M、p__M+D、p__M+d、p__F、p__F+O、p__F+o | M、F 为两种信息集。大写附加离散变化词，小写附加量化前的连续向量 |
| ar_p__、vol_crps__、tail__ 加 word 或 base | 自回归越线概率、波动 CRPS、把波动比率与真值中低于 1 的部分都截到 1 后的 CRPS |
| ipd__ 加 word、base、vol、risk、ratio | 下一组 I/P/D 的联合负对数似然损失 |

除上表注明字段外均为 float32。浏览器加载对应脚本后，可使用以下函数逐列解包：

```js
const data = QData["observations/cohort"]
const classes = {uint32: Uint32Array, uint8: Uint8Array, float32: Float32Array, float64: Float64Array}
async function column(name) {
  const {dtype,bytes} = data.columns[name]
  const raw = Uint8Array.from(atob(bytes), c => c.charCodeAt(0))
  const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"))
  return new classes[dtype](await new Response(stream).arrayBuffer())
}
```
