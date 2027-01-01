/* Executive research overview landing page for QuantLLM. */
(() => {
  "use strict";
  const {ic, doc} = Q;
  Q.views.overview = async (opt, host) => {
    document.title = "QuantLLM · 寻找市场的共同语言";
    host.innerHTML = `<div class="ov">
      <section class="ov-hero">
        <div>
          <span class="ov-eyebrow">${ic("wave",14)}北京大学《当代量化交易系统原理与实现》期末项目</span>
          <h1>寻找市场的共同语言</h1>
          <p class="ov-sub">如果不预先规定 K 线作为基本单元，模型能否直接从高频交易数据中自主学习一套<strong>金融行为词汇</strong>，并通过学习行为之间的组合与演化规律生成未来情景？每层交付物都配有<strong>独立、可复算、与现实行情直接绑定</strong>的验证标尺——不靠回测讲故事，而用样本外概率评分、纯编号消融与先签发后结算闭环说话。</p>
          <div class="ov-cta">
            <a class="btn primary" href="#write">${ic("play",15)}打开行为续写台</a>
            <a class="btn" href="#signal?view=july">${ic("script",15)}四个月盲测重算</a>
            <a class="btn tint" href="#paper">${ic("book",15)}阅读完整报告</a>
            <a class="btn quiet" href="demo/FinTokenLM.zip" download>${ic("download",15)}离线小包 4.1 MB</a>
          </div>
          <div class="ov-meta">
            <span>作者：高润宇 · 2400013132</span>
            <span>模型权重：<a class="lnk" href="https://huggingface.co/RunyuGORY/FinTokenLM" target="_blank" rel="noopener">Hugging Face · RunyuGORY/FinTokenLM</a></span>
            <span>运行方式：断网浏览器离线可用 · 零 LLM Token 成本</span>
          </div>
        </div>
        <figure class="ov-preview">
          <img src="docs/images/studio.png" alt="ATOM 行为续写工作台界面预览">
          <figcaption>实盘记录示例 · ATOM（2026-12-31 20:30）：加入 5 位行为词 W 后预报从 24.25% 修正至 <b>11.30%</b>（实测未越线）。</figcaption>
        </figure>
      </section>

      <section class="ov-kpis" aria-label="核心实证指标">
        <div class="ov-kpi"><small>实证覆盖规模</small><b class="blue">102 万+</b><span>市场小时 · 多批未见市场与跨所检验</span></div>
        <div class="ov-kpi"><small>年度未见市场胜率</small><b class="green">31 / 31</b><span>行为词 W 全胜同位宽手工码 C（+2.02% / +2.64%）</span></div>
        <div class="ov-kpi"><small>纯编号去词消融</small><b class="green">−3.62%</b><span>29 个新市场越线 Brier 降幅（25/29 改善）</span></div>
        <div class="ov-kpi"><small>情景路径持续时长</small><b class="blue">−9.8% ~ 11.2%</b><span>384 条续写路径三批误差降幅</span></div>
        <div class="ov-kpi"><small>编码耗时与推理成本</small><b>489 μs · 0 元</b><span>16 市场仅 10 字节净荷 · 零 API Token 费用</span></div>
      </section>

      <section class="stack">
        <div class="ov-sec-head">
          <h2>三阶段架构与核心交付物</h2>
          <p>借鉴大语言模型训练范式，从词汇学习、语法建模一路打通到实时市场验证</p>
        </div>
        <div class="ov-stages">
          <article class="ov-stage">
            <div class="ov-step"><i>1</i><span>Financial Tokenizer</span></div>
            <h3>学习金融行为词汇</h3>
            <p>从 15 秒高频成交提取 64 维微观特征，训练期以 66 个多时间窗未来风险事件监督编码器，聚为 32 类离散行为词 W；推理阶段完全只读历史成交，每 5 分钟输出 19 位符号 [I][P][D][W]。</p>
            <div class="ov-stat">冻结 7 月版迁至 29 个新市场：Brier 降 <b>1.09%</b>；改训版 V 再降 <b>0.41%</b></div>
            <div class="ov-links">
              <a class="lnk" href="#codec">${ic("chip",13)}编码器</a>
              <a class="lnk" href="#words">${ic("squares",13)}32 词典</a>
              <a class="lnk" href="#signal?view=july">${ic("script",13)}盲测重算</a>
            </div>
          </article>
          <article class="ov-stage">
            <div class="ov-step"><i>2</i><span>Financial Language Model</span></div>
            <h3>学习行为演化与情景生成</h3>
            <p>冻结词表，将过去 24 小时 288 组符号打包为仅 748 字节的 .qlm 文件，用两层因果 Transformer 自回归学习 P(Z<sub>t+1</sub> | Z<sub>1</sub>…Z<sub>t</sub>)，生成 384 条未来情景路径并配备直接风险输出头。</p>
            <div class="ov-stat">相对去词重训降 <b>+1.59% ~ +3.19%</b>；五项强基线融合再降 <b>0.492%</b></div>
            <div class="ov-links">
              <a class="lnk" href="#write">${ic("wave",13)}行为续写</a>
              <a class="lnk" href="#value?view=alphabet&g=summer">${ic("gain",13)}纯编号消融</a>
              <a class="lnk" href="#lab">${ic("stats",13)}对照实验</a>
            </div>
          </article>
          <article class="ov-stage">
            <div class="ov-step"><i>3</i><span>Live Verification Platform</span></div>
            <h3>实时预测与闭环验证平台</h3>
            <p>持续拉取公开现货行情，严格执行“目标窗口开始前写盘签发 → 记录交易所时间 → 到期拉取真实成交结算评分”，同时提供可断网运行的独立网页读者。</p>
            <div class="ov-stat">语言模型首轮 7 整点 <b>12/12 全命中</b>；10 字节报文 <b>24/25 轮</b>准时交付</div>
            <div class="ov-links">
              <a class="lnk" href="#live">${ic("radar",13)}实时预报</a>
              <a class="lnk" href="#audit">${ic("checknote",13)}前瞻核验</a>
              <a class="lnk" href="season.html" target="_blank" rel="noopener">${ic("external",13)}season.html</a>
            </div>
          </article>
        </div>
      </section>

      <section class="stack">
        <div class="ov-sec-head">
          <h2>三分钟推荐体验路线</h2>
          <p>按以下四步即可完整验证分词泛化力、语言模型续写、去词消融与实时签发闭环</p>
        </div>
        <div class="ov-tour">
          <a class="ov-tour-card" href="#signal?view=july">
            <span class="ov-num">STEP 01 · 45 秒</span>
            <h3>揭晓 84,796 小时盲测</h3>
            <p>从 55,306 字节纯编号预报档与独立结局档出发，在浏览器中实时重算 W、C、V 三种编码在 29 个新市场上的综合误差。</p>
            <span class="ov-go">进入四个月盲读 ${ic("next",13)}</span>
          </a>
          <a class="ov-tour-card" href="#write">
            <span class="ov-num">STEP 02 · 50 秒</span>
            <h3>体验 748 B 行为续写</h3>
            <p>查看 ATOM 的 24 小时行为序列与 384 条未来路径，尝试点击「换词」或「运行模型」，对比加词与去词的实时预测差异。</p>
            <span class="ov-go">打开行为续写台 ${ic("next",13)}</span>
          </a>
          <a class="ov-tour-card" href="#value?view=alphabet&g=summer">
            <span class="ov-num">STEP 03 · 45 秒</span>
            <h3>查看纯编号去词消融</h3>
            <p>移除词义向量与辅助任务后，检验仅 5 位编号带来的 −3.62% 误差降幅，并切换至五项强基线的概率融合增益视图。</p>
            <span class="ov-go">打开增量检验 ${ic("next",13)}</span>
          </a>
          <a class="ov-tour-card" href="#audit">
            <span class="ov-num">STEP 04 · 40 秒</span>
            <h3>核验实盘签发回执</h3>
            <p>逐条查验在真实行情开始前落盘的预报、交易所服务器时间与到期实际波动，确认模型输出与现实世界持续闭环绑定。</p>
            <span class="ov-go">进入前瞻核验 ${ic("next",13)}</span>
          </a>
        </div>
      </section>

      <section class="ov-figs">
        <figure class="ov-fig">
          <header><h3>样本外累计超额净收益曲线 & 全成本比 EV</h3><a class="lnk" href="#value?view=stack&g=summer&form=without">逐条查验 ${ic("next",12)}</a></header>
          <img src="docs/images/value_curve.svg" alt="样本外累计超额净收益曲线与全成本比区间超额经济价值曲线">
          <p>4 个月冻结外推（29 个新市场 / 84,796 小时）：W 相对去词 T0 净省 +365 点（多抓 +94 次）、相对手工 C 净省 +336 点（少查 321 次），在 5%–50% 全成本比区间 EV 严格第一（峰值 70.7%）。</p>
        </figure>
        <figure class="ov-fig">
          <header><h3>跨市场消融对照：行为词 W vs 硬拼接</h3><a class="lnk" href="#lab">查看全部对照 ${ic("next",12)}</a></header>
          <img src="docs/images/ablation.svg" alt="三批市场上的五项消融对照图">
          <p>三批独立市场上补充 5 位行为词 W 均稳定降损；高维连续特征齐全时采用概率级融合再降 0.492%。</p>
        </figure>
      </section>

      <section class="ov-value">
        <div class="ov-vcard">
          <h3>${ic("target",16)}核心创新与学术价值</h3>
          <p>以“未来风险条件分布”而非历史外形定义市场词汇，并用纯编号消融、跨时间/跨所迁移与概率级融合确立了离散行为表征的独立增量。</p>
        </div>
        <div class="ov-vcard">
          <h3>${ic("bolt",16)}目标用户与落地场景</h3>
          <p>面向量化研究员、多市场风控团队与行情系统开发者。在 17,496 个查看名额模拟中，W 较手工码净多抓 774 次波动放大（+16.7%），同时支持事后自由换题。</p>
        </div>
        <div class="ov-vcard">
          <h3>${ic("chip",16)}工程成本与部署效率</h3>
          <p>16 市场批量编码中位耗时 489 μs、单帧 10 字节；首日相对直接发送 22 项概率省 196 KB。本地 CPU 推理，零付费大模型 API 调用，边际成本趋近于零。</p>
        </div>
      </section>

      <footer class="ov-foot">
        <span>所有统计结果均可由仓库内脚本独立复算 · 界面默认显示北京时间，研究表格使用 UTC</span>
        <div class="ov-foot-links">
          ${doc("docs/课堂演示.md","课堂演示稿")}
          ${doc("docs/实验索引.md","实验索引")}
          ${doc("docs/复现路线.md","复现路线")}
          ${doc("离线演示说明.md","离线演示说明")}
          <a class="lnk" href="pocket.html" target="_blank" rel="noopener">pocket.html ${ic("external",12)}</a>
          <a class="lnk" href="reader.html" target="_blank" rel="noopener">reader.html ${ic("external",12)}</a>
        </div>
      </footer>
    </div>`;
  };
})();
