"""Render the 32-word Markdown index from the same JSON used for the web."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
current = json.loads((ROOT / 'words.json').read_text())['words']
archive = json.loads((ROOT / 'landmarks.json').read_text())['words']
head = """# 32 个 W 词怎样读

每个编号对应 2026 年 9 月版的一个实际词。命名依据构词月的历史中位数，描述的是它出现之前的一小时。标的都来自现货市场，时间为 UTC。词只占五位。一个词可以覆盖很多种走势。

例如 W00 与 W31。9 月的 W00 中，大约一半的小时方差集中在一次 15 秒变动里。到最后 15 分钟，波动速度已经降到前 45 分钟的四成，但刚刚过去的一小时仍然很剧烈。12 月遇到 W00 的 520 个窗口中，未来一小时继续按相对尺度放大的有 12 次，仍越过绝对波动线的有 339 次。W31 处在另一端。它往往出现在交易极静的时段，12 月 1,336 次中有 1,114 次相对放大，只有 2 次越线。词表按相对放大的估计概率排序。如果想判断绝对风险，还需要知道行情原来有多剧烈。

## 逐词核对

「活跃」指过去一小时 240 个 15 秒格中有成交的比例。「速度」指末 15 分钟与前 45 分钟每五分钟平均笔数之比，分子分母都加了 0.1 个本市场历史笔数单位。这两列取 9 月中位数。后两列是 12 月真实发生次数，分母为同一行的窗口数。相邻五分钟起报有重叠，次数不能视为独立试验。

|词|历史描述|活跃|速度|12 月窗口|相对放大|绝对越线|
|---|---|---:|---:|---:|---:|---:|"""
lines = [head]
for row in current:
    p = row['prob']['dec']
    m = row['medians']
    lines.append(f"|W{row['id']:02}|{row['title']}|{m['active']:.1%}|{m['pace']:.2f}×|{p['n']:,}|"
                 f"{round(p['n']*p['amp']):,}|{round(p['n']*p['risk']):,}|")
lines.append("""
## 如果换一个市场，原来的解释还成立吗

从 14 个描述量中取 9 月在同一小时波动档内偏离均值最大的一项。箭头给出相对方向。「分市场」按 12 月单独一个市场的同档均值重算，至少 20 个窗口并且覆盖 3 个 UTC 日期才计入，显示方向相同数与合格市场数。空白表示样本不够。

「旧表召回」把 12 本历史词表先用 10–11 月的 BASE 交易重新对应到 9 月版，再对同一批 12 月新标的逐条比对。给定 9 月版已经把这条记为该词，旧表经对齐后仍给出该词的比例即为召回率。每条观测跨 12 本表重复使用，不能当成独立月份的胜率。「旧表同向」只统计新旧赋码各至少出现 100 次的旧表，查看该描述是否保留原方向。编号的一致性比描述方向一致更难达到。

|词|最突出的历史特征|分市场|旧表召回|旧表同向|阅读时注意|
|---|---|---:|---:|---:|---|""")
for row, old in zip(current, archive):
    assert row['id'] == old['id']
    s = row['signature'][0]
    arrow = '↑' if s['sign'] > 0 else '↓'
    markets = f"{s['assetsSame']}/{s['assetsN']}" if s['assetsN'] else '—'
    stable = f"{old['first']}/{old['eligible']}" if old['eligible'] else '—'
    lines.append(f"|W{row['id']:02}|{s['label']}{arrow}|{markets}|{old['recall']:.1%}|{stable}|"
                 f"{row['caution']}|")
lines.append("""
## 追溯真实窗口

[词条数据](words.json)的 `sample` 和 `trainingSample` 分别给出 12 月和 9 月最接近本词中心的历史。每条记录有交易对代码、UTC 秒、连续 12 个五分钟历史块、一个缓冲块和 12 个未来块。另给出 `contrast`，在相同 UTC、相同过去一小时波动档并且价格路径与相对成交笔数接近的两个市场里找不同词。W03 没有合格的 12 月对照，使用了 11 月的记录，其他词均使用 12 月。可见阶段和样本计数详见[复核方法](README.md)。
""")
(ROOT/'词典.md').write_text('\n'.join(lines))
