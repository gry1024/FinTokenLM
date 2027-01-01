/* Compare a single intervention using the same market hours, then unpack the aggregate. */
(() => {
  "use strict";
  const {S,$,ic,esc,doc,num,sign,pc,tip,tone,segment,link,action,popup}=Q;
  const groups={
    cohort:["换市场 · 32","2025.08 – 2026.07","先用 2025 年 4 月的归档抽出 32 个市场，后来资料中断的保留能结算的部分。"],
    early:["早一年 · 16","2024.08 – 2025.07","再抽 16 个市场，换一整年，从词表开始按月重训。研究设计用过更晚的数据。"],
    transfer:["再抽样 · 30","2025.08 – 2026.07","2025 年 4 月再抽 32 个市场，其中 2 个在观察开始前退出，30 个可评分，4 个中途停止。"],
    prior:["更早十个月","2023.10 – 2024.07","按 2023 年 6 月条件另抽 16 个市场，逐月重训，将同一方案向更早历史区间延伸，检验跨周期稳健性。"],
    client:["开发组 · 16","2025.08 – 2026.07","研究初期的 16 个开发市场，用于构建表征与对照实验设计。"],
    blind:["12 月 · 16","2026.12.02 – 12.30","模型锁定后启用的 16 个新市场，训练组扩至 63 个，覆盖 29 天留出窗口。"]
  };
  const ipd="I 记波动强度，P 记成交节奏，D 记位移和单跳。多传一个 W，每天多 180 字节。去词版从头训练，小时和下一步的训练目标相同。";
  const designs={
    baseline:["加词与去词","行为词在什么条件下有用？","直接预测未来一小时波动越线的概率，比较同一批整点的均方误差。","docs/复验方案.md",[
      ["plus","IPD 加 W","只发 IPD","v1","brier:word/base",ipd],
      ["cost","IPD 加 W","IPD 加相对波动档","same","brier:word/ratio","都是五位。一边用多任务条件分布学到的词，另一边只给出专门网络对未来波动相对当前水平的估计，切成 32 档。"],
      ["raw","连续成交加 W","连续成交 X","v1","brier:raw_word/raw","X 已经包含制词用到的 64 个历史特征。再给出 W，可以检验同一批数据先加工一次，对这个规模的读者是否有帮助。"],
      ["versus","IPD 加 W","连续成交 X","v1","brier:word/raw","整套短码替换连续输入。比较分别重训的两种系统，与只加一列 W 的实验分开看。"],
      ["candle","IPD 加 W","分钟 K 线","v1","brier:word/candle","分钟组由分钟量价、笔数和主动成交额构造 64 个连续特征；短码组还看到了分钟内的波动。这两组同时改变了采样和表征。"],
      ["tape","连续成交 X","分钟 K 线","v1","brier:raw/candle","比较两组连续输入，保留相同的时序模型，用于将采样粒度收益与行为表征收益解耦评估。"]
    ]],
    resolution:["K 线也学词","赢过分钟线，靠的是哪一步？","让两套输入都学 32 个词。下方三步相加还原总差，比较同样 19 位时还能看见多少分钟内的信息。","experiments/resolution/方案.md",[
      ["tokens","分钟短码 K19","分钟连续 K","resolution","brier:minute19/candle","预测当天只看分钟级行情。把 64 个连续特征换成用相同分钟数据写成的 19 位。标签、警戒线、训练目标始终相同。"],
      ["prefix","细主干 ＋ 分钟词","分钟短码 K19","resolution","brier:minute_word/minute19","最后五位继续用分钟行情学到的 Wᴋ。用 15 秒成交重算强度及其尺度、位移与集中度。节奏 P 仍由同样的成交笔数得到。"],
      ["last","细主干 ＋ 原词 W","细主干 ＋ 分钟词","resolution","brier:word/minute_word","I/P/D 固定。只有最后五位 W 额外看到了 15 秒的交易细节。两套词典的教师回答相同的 66 个问题。"],
      ["km","细主干 ＋ 分钟词","细主干 ＋ 分钟形态","resolution","brier:minute_word/minute_shape","主干相同，最后五位都从分钟线学习，一套按后续事件的概率组织词表，另一套按历史形态聚类。"],
      ["xm","细主干 ＋ 原词 W","细主干 ＋ 细形态","resolution","brier:word/shape","重复上面关于学习目标的比较，这次两套词表都使用 15 秒交易摘要。"],
      ["all","原版 19 位","分钟短码 K19","resolution","brier:word/minute19","同样的位宽、训练时段、监督和读者，整套输入由分钟换成 15 秒。"],
      ["end","原版 19 位","分钟连续 K","resolution","brier:word/candle","分解前的起点与终点。换了交易粒度，也换了表示。"]
    ]],
    quarter:["两份意见","完整连续模型能从行为模型里借到什么？","连续模型保留 75%，另一套行为读者贡献 25%。先定比例，再在两批未用于选权重的市场上比较。","experiments/prior/预案.md",[
      ["mix","连续 ¾ ＋ 加词 ¼","只读连续 X","quarter","raw","两套模型对同一小时各报一次。连续模型 X 已读过制词的全部输入。比较额外花一次推理是否改善预报。两个模型的误差可能互补。"],
      ["base","第二份意见用 W","第二份去词重训","quarter","base","两边都保留四分之三的连续模型概率。只换另外四分之一，检验其中的行为词有没有用。"],
      ["repeat","第二份意见用 W","再训连续模型","quarter","repeat","同样多跑三个种子。换成另外一套只看连续输入的模型，分开检验多个随机种子的作用。"],
      ["shape","第二份意见用 W","改传历史形态","quarter","shape","其余预算相同，行为词换成同样五位的历史形态码。"],
      ["ratio","第二份意见用 W","改传相对波动档","quarter","ratio","五位都留给专门预测未来相对波动的编号。这一行是预设主比较以外的补充。"],
      ["soft","第二份意见用 W","用制词前的向量","quarter","soft","同一个教师的连续输出。作为补充比较，量化前的向量占用空间更大。"]
    ]],
    rollout:["自由续写","越线以后，词能留下多少风险？","每次续写 384 种未来。在看未来之前，按过去一小时是否已经越线来分组。","docs/冲击后的预测.md",[
      ["high","已越线 · 波动分布","去词续写","ar","high:vol_crps:word/base","比较两组完整续写。在刚经历剧烈波动的截点，生成分布离下一小时实际波动有多远？该组按过去分，不按未来分。"],
      ["normal","未越线 · 波动分布","去词续写","ar","normal:vol_crps:word/base","过去一小时波动还在警戒线下。与上一行使用相同路径和同一评分。"],
      ["all","全部 · 波动分布","去词续写","ar","vol_crps:word/base","把两组按实际的数量合回去。常态占比很高，局部优势在总体均值里会缩小。"],
      ["tail","已越线 · 分布上尾","去词续写","ar","high:tail:word/base","只累计警戒线以上的分布误差，实际结局在警戒线以下的样本仍然计分。"],
      ["event","已越线 · 再越线概率","去词续写","ar","high:brier:word/base","384 条路径中下一小时越线的比例。这与从相同历史直接读出的一小时概率是两个估计。"],
      ["up","全部 · 上涨概率","去词续写","ar","direction:word/base","把场景里的净位移还原，按是否上涨计分。方向预测和风险预测是两道不同的题。"]
    ]],
    recovery:["退警时间","警报响起后，这一小时还要看多久？","每五分钟看一次，预测最后一次仍在警戒线以上的时刻。横轴是等级概率分数 RPS 的降幅。","docs/退警时刻.md",[
      ["matched","同解码 · 加 W","同解码去词","recovery","rps:gru_word/gru_base","给两边同样的自回归 GRU，未来只生成 I/P/D。W 仅在历史输入出现。续写阶段无需预测 W，因而更能单独辨别历史上的词在起作用。"],
      ["sequence","原续写 · 加 W","原续写去词","recovery","rps:v1_word/v1_base","直接使用原版两套 Transformer 自由续写。每条路径把过去确定的波动逐段移出，补进模拟的未来，找出最后一个仍然越线的五分钟。"],
      ["extra","同解码 · X 加 W","同解码 X","recovery","rps:gru_raw_word/gru_raw","统一解码，历史从离散输入改成完整连续输入 X，比较上面是否还要加 W。"],
      ["continuous","同解码 · IPD 加 W","同解码 X","recovery","rps:gru_word/gru_raw","两种历史读法都生成同样的符号，直接比较 19 位短码能否替代连续输入。"],
      ["shape","同解码 · IPD 加 W","同解码形态码","recovery","rps:gru_word/gru_shape","历史的其他分量不变，只把行为词换成同位宽的形态编号。"],
      ["soft","同解码 · IPD 加 W","同解码连续向量","recovery","rps:gru_word/gru_soft","量化前教师输出可用时，行为词是否损失部分信息。"],
      ["table","原续写 · 加 W","历史条件表","recovery","rps:v1_word/table","历史表按照确定性下界、过去一小时和六小时的波动水平分组。不引入未来成交数据。"]
    ]],
    price:["同为五位","拿掉五位换成更熟悉的指标","其他三个输入分量不变。每一项都使用相同的时序结构和训练轮次。","docs/同位宽序列实验.md",[
      ["ratio","行为词 W","相对波动档","same","brier:word/ratio","用 32 档专门描述预测的一小时波动相当于过去的几倍。和 W 的传输长度完全相同。"],
      ["vol","行为词 W","绝对波动档","same","brier:word/vol","只训练一小时波动水平，再把它压成 32 档。"],
      ["risk","行为词 W","越线概率档","same","brier:word/risk","只教网络回答未来会不会越线，把概率按训练月的中心压成 32 档。"],
      ["shape","行为词 W","过去的形态","v1","brier:word/shape","同一批输入、同样 32 类。形态码只看过去相似性，W 在造词时学习后续变化的条件分布。"],
      ["continuous","行为词 W","量化前的向量","v1","brier:word/soft","额外的连续向量是学习 W 的中间结果，作为高带宽上界参照，不作 5 位码长约束。"],
      ["next","行为词 W","不带 W","v1","ipd:word/base","换题。只评下一组 I/P/D 的联合对数损失。两边都能预测的符号才参与计分。"]
    ]],
    input:["同源信息","如果保留原始输入，读者还需要词吗？","给两边相同的可用信息，额外的离散码只由该组已知输入计算。","docs/条件变化词前瞻.md",[
      ["W","X 加 W","X","v1","brier:raw_word/raw","从历史成交连续特征 X 就能计算 W。比较看见 X 和同时看见 X 与 W 的两套模型。"],
      ["D","M 加变化词 D*","M","equal","brier:M+D/M","M 由 X 和 24 个物理量组成。D* 记录教师读到 X 前后对 66 个问题的判断改动。与 IPD 中的 D 分开。"],
      ["O","F 加顺序词 O*","F","equal","brier:F+O/F","F 在 M 上加入 64 个块内次序特征。O* 量化教师看到这些细节后的变化。双方以同样的数值精度读取 F。"],
      ["d","M 加变化词 D*","M 加连续变化","equal","brier:M+D/M+d","量化前的连续变化和五位编号都由同一套教师产生。看量化有没有额外好处。"],
      ["o","F 加顺序词 O*","F 加连续变化","equal","brier:F+O/F+o","仅把连续变化换成五位编号，控制可用信息一致以单独衡量离散化效应。"],
      ["extra","M 加顺序词 O*","M","equal","brier:M+O/M","与前四项的输入要求不同。这一次 O* 把 M 没有看到的块内次序传了过来。"]
    ]],
    grammar:["词的次序","同样的一袋词，换顺序有差吗？","另用只读最近一小时的轻量预测器。比较增加词的先后位置后，越线概率是否更准。","docs/词的组合.md",[
      ["slope","加上词的时间趋势","保留词频","slope","brier:w_slope/w_bag","保留最后一个词，比较此前各词出现次数与再加时间变化斜率的读法。"],
      ["shuffle","真实词序","随机重排","slope","brier:w_slope/w_shuffle","随机重排前 11 个位置，保持数量、最后一项和模型容量。"],
      ["shape","行为词趋势","形态码趋势","slope","brier:w_slope/shape_slope","把相同的读法用在过去形态聚类的词上，分辨是否只有条件分布词才能发挥作用。"],
      ["vol","行为词趋势","绝对波动趋势","slope","brier:w_slope/vol_slope","给专用波动码同等长度、同样的顺序信息。"],
      ["brief","控制 IPD 后加趋势","控制 IPD 后仅词频","brief","brier:w_slope/w_bag","双方再看相同的 11 个强度、节奏、位移摘要。观察额外的趋势信息还能剩下多少。"],
      ["together","控制 IPD 的真实词序","同样上下文打乱词序","brief","brier:w_slope/w_shuffle","保持物理摘要不变，乱序只作用在词上。"]
    ]],
    tune:["路径修正","只改变读法，原来的 384 条走势还能用吗？","保持抽到的路径不变，让分布接近模型直接给出的一小时概率，再和原权重各取一半。","docs/路径重估.md",[
      ["CRPS","调权后 · 加词","原权重 · 加词","projection","crps:word.guided/word.ar","用同一个时刻、同一组已生成的路径。小时读数参与调权，没有读到真正结局。"],
      ["base","调权后 · 去词","原权重 · 去词","projection","crps:base.guided/base.ar","同样的调权给去词模型，检验提升是否依赖 W。"],
      ["word","调权后 · 加词","调权后 · 去词","projection","crps:word.guided/base.guided","同样的重估方法，换行为词输入。"],
      ["direct","调权后 · 加词","直接读小时分布","projection","crps:word.guided/word.direct","重加权作用于已有 384 条生成路径，适合检验分布修正空间。"],
      ["event","调权后 · 越线概率","原权重 · 加词","projection","brier:word.guided/word.ar","同一批路径按两种权重计算越线比例。"],
      ["tail","调权后 · 上尾","原权重 · 加词","projection","tail:word.guided/word.ar","只累计警戒线以上的分布误差，所有未来结局都保留。"]
    ]]
  };
  const number=p=>p<0.001?"< 0.001":num(p,3);
  const short=n=>n==null?"—":sign(n,2)+"%";
  const term=(x,n)=>x&&Math.abs(x)<.005?sign(x,Math.abs(x)<.0005?4:3):sign(x,n);
  const ci=(r,n=2)=>r?.length===2?term(r[0],n)+" ~ "+term(r[1],n):"—";
  const metric=k=>k.startsWith("rps:")?"RPS":k.includes("crps")?"CRPS":k.includes("tail")?"上尾 CRPS":k.includes("ipd:")?"联合 NLL":"Brier";
  const rank=r=>r.ci?.[0]>0?"up":r.ci?.[1]<0?"down":"even";
  const interpretation=r=>r.holm>=.05&&rank(r)!=="even"?"待进一步检验":({up:"误差降低",down:"低于对照",even:"差异未达显著"})[rank(r)];
  const f=(x,span)=>(50+50*x/span).toFixed(4)+"%";
  const url=(s,options={})=>link("lab",{group:s.group,tab:s.tab,pair:s.id,...options});
  const pair=(block,r)=>block?.[r[3]]?.pairs[r[4]];
  const available=(z,g,d)=>d[4].some(k=>pair(z.data[g],k));
  const status=(r)=>`<span class="chip ${r.holm>=.05?"":rank(r)==="up"?"good":rank(r)==="down"?"warn":""}">${interpretation(r)}</span>`;
  const joint=(s,k)=>["cohort","early"].includes(s.group)&&Object.values(s.data.joint).flat().find(x=>x.task===k[3]&&x.contrast===k[4]);
  const tabs=(s)=>Object.entries(designs).filter(([,d])=>Object.keys(groups).some(g=>available(s.data,g,d))).map(([key,d])=>`<a href="${url(s,{group:available(s.data,s.group,d)?s.group:(key==="quarter"?"transfer":"cohort"),tab:key,pair:null})}" ${s.tab===key?'aria-current="page"':''}>${d[0]}</a>`).join("");
  function channels(s) {
    const z=s.data.data[s.group].resolution.channels;
    if(!z)return "";
    const a=z.all,share=a.intensity.diff/a.all.diff;
    const pts=r=>sign(r.diff*1e5,2);
    const detail=(label,v)=>`<div><span>${label}</span><b>${pts(v)}</b>
      <small>95% 区间　${ci(v.ci.map(n=>n*1e5))}</small></div>`;
    const inside=z.high.intensity;
    return `<details class="fx-channel" ${s.id==="prefix"?"open":""}>
      <summary><span>第 2 步，细到 15 秒</span><span class="fx-share"><i style="width:${share*100}%"></i></span>
        <strong>强度与尺度 ${pc(share,1)}</strong><span>位移与集中度 ${pc(1-share,1)}</span>
        <span class="fx-tell">看拆分 ${ic("next",13)}</span></summary>
      <div class="fx-parts">${detail("强度与尺度贡献",a.intensity)}${detail("位移与集中度贡献",a.direction)}${detail("只换强度相比只换位移",a.contrast)}</div>
      <p>词和成交笔数不动。先改强度和先改位移各算一次，取平均贡献。单位为每十万次预报减少的 Brier 之和。</p>
      <div class="between wrap"><p>起报前已越线的 ${pc(inside.n/z.n,1)} 记录，贡献了强度与尺度改善的 ${pc(inside.diff*inside.n/(a.intensity.diff*z.n),1)}。</p>
        <div class="row wrap">${doc("experiments/resolution/channels/README.md","查看计算过程")}${doc("experiments/resolution/channels/report.json","原始结果")}</div></div>
    </details>`;
  }
  function decomposition(s) {
    const items=[["分钟改成短码","tokens"],["细化 I 与 D","prefix"],["细化 W","last"],["合计降损","end"]];
    return `<div class="fx-split"><div><b>Brier 绝对差</b><span>每 10 万次预报</span></div>
    ${items.map(([label,id],i)=>{
      const x=s.rows.find(p=>p.k[0]===id).r.absolute*1e5;
      return `<a href="${url(s,{pair:id})}" ${s.id===id?'aria-current="true"':''}><span>${label}</span><b class="${tone(x)}">${sign(x,2)}</b></a>`;
    }).join("")}</div>`;
  }
  function forest(s) {
    const rows=s.rows, max=Math.max(...rows.flatMap(x=>x.r.ci||[Math.abs(x.r.percent)]).map(Math.abs));
    const step=max<2?.25:max<5?.5:max<10?1:2;
    const span=step*Math.ceil((max+.06)/step);
    const axis=`<div class="fx-axis"><span>−${num(span,step<1?2:0)}%</span><span>0</span><span>+${num(span,step<1?2:0)}%</span></div>`;
    return `<div class="fx-frame"><div class="fx-grid fx-cap">
      <span>候选方案</span><span>对照</span>${axis}<span>相对降损</span><span>配对 95% 区间</span><span>改善市场</span></div>
      ${rows.map(({k,r})=>{
        const [lo,hi]=r.ci||[r.percent,r.percent];
        return `<a class="fx-grid fx-line ${rank(r)}" href="${url(s,{pair:k[0]})}" ${s.id===k[0]?'aria-current="true"':''}>
          <b>${k[1]}</b><span class="fx-ref">${k[2]}</span>
          <span class="fx-scale" aria-hidden="true"><i style="left:${f(lo,span)};width:${(hi-lo)*50/span}%"></i><em style="left:${f(r.percent,span)}"></em></span>
          <b class="fx-size">${short(r.percent)}</b><span class="fx-ci">${ci(r.ci)}</span><span class="fx-won">${r.wins} / ${r.assets}</span>
        </a>`;
      }).join("")}</div>`;
  }
  function bars(s,r) {
    const labels=s.info.months;
    const vs=r.monthly||[];
    if(vs.length<2)return `<div class="fx-empty">当前样本覆盖单月留出期，展示整体结果。</div>`;
    const peak=Math.max(...vs.map(Math.abs),1.e-5);
    return `<div class="between meta"><span>按月 · UTC</span><span>${vs.filter(x=>x>0).length} / ${vs.length} 个月改善</span></div>
      <div class="fx-months">${vs.map((x,i)=>`<span tabindex="0" ${tip(labels[i]+"　"+short(x))} class="${tone(x)}"><span><i style="height:${Math.abs(x)*47/peak}%;${x<0?'top':'bottom'}:50%"></i></span><small>${i===0||labels[i]?.endsWith("-01")?labels[i]?.slice(2).replace("-","/"):labels[i]?.slice(-2)}</small></span>`).join("")}</div>`;
  }
  function markets(s,r) {
    if(!r.by_asset?.length)return "";
    const list=r.by_asset.map((x,i)=>[x,s.info.assets[i]]).filter(([x])=>Number.isFinite(x)).sort((a,b)=>b[0]-a[0]);
    return `<div class="fx-markets"><div class="between meta"><span>按市场 · 从高到低</span><span>逐一剔除后　${ci(r.loo)}%</span></div>
      <div class="fx-tags">${list.map(([x,a])=>`<span tabindex="0" class="chip ${x>0?"good":x<0?"warn":""}" ${tip(a+"　"+short(x))}>${esc(a)}</span>`).join("")}</div></div>`;
  }
  function extra(s) {
    const {k,r}=s.selected,j=joint(s,k);
    const name=metric(k[4]);
    const granular=k[3]==="resolution",single=k[3]==="quarter",time=k[3]==="recovery",folder=s.group==="transfer"?"experiments/transfer/results/":"data/results/panels/"+s.group+"/";
    const raw=granular?"experiments/resolution/results/decomposition.json":single||(s.group==="prior"&&!time)?"experiments/prior/results/"+s.group+".json":time?"experiments/recovery/results/"+s.group+".json":folder+k[3]+".json";
    const audit=granular?"experiments/resolution/README.md":single||(s.group==="prior"&&!time)?"experiments/prior/README.md":time?"experiments/recovery/README.md":s.group==="transfer"?"experiments/transfer/README.md":"data/proof/README.md";
    const note=granular?`<p>${r.holm==null?"补充比较。":"取四组中最大的 p，对五个比较做 Holm 校正，p = "+num(r.holm,4)+"。"} 绝对差折合每十万次预报 ${sign(1e5*r.absolute,2)} 分。</p>`:single?`<p>${s.group==="prior"?"与 2025 至 2026 年的样本不重叠。":"这批与同年复验共享市场冲击。"}${r.holm==null?"这项未列入四项主检验。":(r.family==="combined"?"两批联合":"目前仅列这批的四项")+" Holm 校正后 p = "+num(r.holm,4)+"。"} 还需看等价的专用码。</p>`:time?`<p>从预留五分钟后算，观察上限为 60 分钟。在更早的时刻一度退警，之后又越线，也要计入。${r.holm==null?"补充比较。":"四项 Holm 校正 p = "+num(r.holm,4)+"。"}</p>`:j?`<p>两批复验均取同一项，采用较大的检验 p 值，再做组内 Holm 校正。校正后 p ${j.holm<.001?"&lt; 0.001":"= "+num(j.holm,4)}。</p>`:
      `<p>本行以配对区间描述，${r.holm==null?"未列跨问题校正值":"该组内 Holm 调整后 p "+(r.holm<.001?"&lt; 0.001":"= "+num(r.holm,4))}。各行均按配对区间与校正 p 值统一报告，便于横向对照。</p>`;
    return `<section class="card fx-drawer">
      <div class="fx-evidence"><div class="between wrap"><h2>${k[1]} <span>对</span> ${k[2]}</h2>${status(r)}</div>
      <p>${k[5]}</p>
      <div class="fx-math"><div><span>对照 · ${name}</span><strong>${num(r.reference,6)}</strong></div>${ic("next",16)}<div><span>候选 · ${name}</span><strong>${num(r.model,6)}</strong></div><div><span>相对降低</span><strong class="${tone(r.percent)}">${short(r.percent)}</strong></div></div>
      <div class="meta">${num(r.n)} 个市场小时　·　双侧 p ${r.p<.001?"&lt; 0.001":"= "+number(r.p)}</div>
      ${note}
      <div class="row wrap">${doc(s.group==="prior"&&!time&&!granular?"experiments/prior/预案.md":s.design[3],"读实验方案")}${doc(raw,"原始汇总")}${doc(audit,"逐行复算")}${single?`<a class="lnk" href="#budget?group=${s.group}">测算调用成本 ${ic("next",14)}</a>`:""}</div></div>
      <div class="fx-trend">${bars(s,r)}${markets(s,r)}
        <div class="fx-pills">${Object.entries(s.data.data).map(([g,z])=>{
          const m=pair(z,k);return m?`<a href="${url(s,{group:g})}" ${g===s.group?'aria-current="true"':''}><small>${groups[g][0].split(" ·")[0]}</small><strong class="${tone(m.percent)}">${short(m.percent)}</strong></a>`:"";
        }).join("")}</div>
      </div></section>`;
  }
  function help() {
    popup("怎样看这张图",`<div class="prose">
      <h3>每一行都在问一种改动</h3><p>比较同一个市场、同一个整点、同一个实际结果上的预报。用对照损失减去候选损失，再除以对照损失。右侧表示误差变小。2% 降损指相对基准概率损失降低 2%，属于概率校准精度指标，与策略收益率或分类准确率分属不同维度。</p>
      <h3>三类评分指标说明</h3><p>Brier 评分是预测概率与实际 0 或 1 之差的平方。若报 20%，有事件时得 0.64，无事件时得 0.04。CRPS 评价整张分布，可理解为把不同阈值的 Brier 沿数轴累加。NLL 用实际下一组符号得到的负对数概率。RPS 用 12 个五分钟检查点的概率，依次看最后一次越线是否达到该时刻，平均这 12 个 Brier。所有损失都越低越好。</p>
      <h3>横线有多长</h3><p>市场会一起波动。用连续七天作一个时间块，同一小时所有市场一起抽。重复 6,000 次，取降损分布的中间 95%。区间包含零表示当前样本下差异未达显著；该区间衡量测试时段抽样波动。</p>
      <h3>为什么还看校正值</h3><p>四项主比较预先设定，两批复验取较大 p 值后做 Holm 多重校正；探索性补充比较单列呈现，与主检验分层解读。</p>
      <p>${doc("docs/复验方案.md","复验方案")}　${doc("docs/指标解释.md","指标解释")}</p></div>`);
  }
  Q.views.lab=async(opt,host,valid)=>{
    const [data,x,additional]=await Promise.all([S.file("research"),S.file("transfer"),S.file("extensions")]);
    data.data.transfer=x.data;data.action.transfer=x.action;
    for(const [g,z] of Object.entries(additional))Object.assign(data.data[g]??={},z);
    if(!valid())return;
    let group=Object.hasOwn(groups,opt.group)?opt.group:"cohort";
    const tab=Object.hasOwn(designs,opt.tab)&&Object.keys(groups).some(g=>available(data,g,designs[opt.tab]))?opt.tab:"baseline", design=designs[tab];
    if(!available(data,group,design))group=tab==="quarter"?"transfer":"cohort";
    if(tab==="recovery"&&opt.view==="plan"){
      return Q.schedule({host,valid,opt,group,options:Object.entries(groups).filter(([g])=>available(data,g,design)).map(([g,[label]])=>[g,label])});
    }
    const block=data.data[group];
    const rows=design[4].flatMap(k=>pair(block,k)?[{k,r:pair(block,k)}]:[]);
    const selected=rows.find(({k})=>k[0]===opt.pair)||rows[0];
    const s={group,tab,design,id:selected.k[0],selected,data,rows,info:block.v1};
    const excluded=rows.length!==design[4].length;
    const cohortSize=tab==="recovery"?num(block.recovery.n)+" 个已越线市场小时":num(s.info.n)+" 个市场小时　·　越线 "+pc(s.info.events/s.info.n,2);
    host.innerHTML=`<div class="fx-lab">
    <header class="page-head">
      <div><h1>对照实验</h1><p>比较同一批市场、同一小时的结果。正数表示候选方案误差更小。</p></div>
      <div class="row wrap">${tab==="recovery"?`<a class="btn primary" href="${link("lab",{group,tab,view:"plan"})}">${ic("clock")}评估持续时长</a>`:""}<button class="btn" data-act="lab-guide">${ic("help")}图表读法</button><a class="btn" download href="${s.tab==="resolution"||s.tab==="quarter"||s.tab==="recovery"||s.group==="prior"?"data/results/panels/expanded.csv":group==="transfer"?"experiments/transfer/results/all.csv":"data/results/panels/comparisons.csv"}">${ic("download")}结果表格</a><a href="${link("shift",{group,pair:tab==="quarter"?"mix":null})}" class="btn primary">换算决策收益${ic("next",14)}</a></div>
    </header>
    <div class="between wrap fx-sets">${segment(Object.entries(groups).filter(([g])=>available(data,g,design)).map(([key,[label]])=>[key,label]),group,"lab-group","选择样本")}
      <div class="meta" ${tip(groups[group][2])}>${groups[group][1]}　·　${cohortSize}</div>
    </div>
    <section class="card fx-study"><nav class="fx-tabs">${tabs(s)}</nav>
      <div class="fx-block between wrap"><div><h2>${design[1]}</h2><p>${design[2]}</p></div><div class="fx-key"><i></i>低于对照<i></i>差异未达显著<i></i>误差降低</div></div>
      ${tab==="resolution"?decomposition(s)+channels(s):""}
      ${forest(s)}
      <div class="cardfoot between wrap"><span>${excluded?"本组仅列已完成的同组对照。":""}选择一行查看逐月结果　·　圆点是相对降损，横线是 95% 区间</span><button class="lnk" data-act="lab-guide">按周整组抽样 ${ic("info",13)}</button></div>
    </section>${extra(s)}</div>`;
    const nav=$(".fx-tabs");
    const current=$("[aria-current]",nav);
    if(current.offsetLeft>nav.clientWidth-80)nav.scrollLeft=current.offsetLeft-nav.offsetLeft-15;
    Q.cache.lastLab=s;
  };
  action("lab-guide",help);
  action("lab-group",id=>{location.hash=url(Q.cache.lastLab,{group:id});});
})();
