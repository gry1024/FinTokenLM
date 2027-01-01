/* Closed cases only. No requests to forecasts, accounts or live tapes. */
(() => {
  "use strict";
  const {S, $, $$, ic, num, pc, bp, hm, stamp, clamp, code, chip, word, glyph, hues,
         help, action, segment, link, doc, popup} = Q;
  const tabs = [["BTC","波动低估"],["FIL","两所价差"],["PORTAL","预警时差"]];
  const second = t => stamp(t).slice(11);
  const date = t => stamp(t).slice(0,10);
  const eventTime = (c, clock) => {
    const [hms, fraction="0"]=clock.split(".");
    return Date.parse(c.utc.slice(0,10)+"T"+hms+"Z")/1000+Number("0."+fraction);
  };
  const millis = t => second(Math.round(t*1000)/1000)+"."+(Math.round(t*1000)%1000+"").padStart(3,"0");
  const tone = ["var(--blue)","var(--green)","var(--orange)","var(--sub)"];
  const legend = (k,s,bar=false) => `<span class="rp-key"><i style="background:${tone[k]}" class="${bar?"rp-box":""}"></i>${s}</span>`;
  const pair = (label,value) => `<div class="between rp-pair"><span>${label}</span><b>${value}</b></div>`;
  const stat = (label,value,detail,cls="") => `<div><span>${label}</span><strong class="${cls}">${value}</strong><small>${detail}</small></div>`;
  const notes = list => `<section class="card rp-notes">${list.map(([title,body])=>`<div><h3>${title}</h3><p>${body}</p></div>`).join("")}</section>`;
  const foot = (msg,path,title) => `<div class="between wrap meta rp-foot"><span>${msg}</span>${doc(path,title)}</div>`;
  const namedWord = id => `<a class="rp-word" href="${link("words",{id})}" ${Q.tip("词典标签描述同类样本的常见走势。查看词义 · "+Q.W[id].title)}>${word(id,18)}${Q.captions[id]}${ic("next",13)}</a>`;
  const tick = (i,n) => (i+.5)*100/n;
  const timeRange = t => hm(t+300)+"–"+hm(t+3900);
  let view;

  function pageTop(a) {
    return `<header class="page-head"><div><h1>冲击复盘</h1></div>
      <div class="row"><button class="btn small" data-act="rp-info">${ic("book",15)}读法与来源</button>
      <button class="btn small" data-act="rp-csv">${ic("download",15)}导出明细</button></div></header>
      <nav aria-label="复盘案例" class="rp-tabs">${tabs.map(([k,v])=>
      `<a href="${link("replay",{case:k})}" ${a===k?'aria-current="page"':''}><b>${k}</b><span>${v}</span></a>`).join("")}
      <span class="meta">${ic("clock",14)}北京时间</span></nav>`;
  }

  // All time labels are HTML. Never scale text as an SVG is resized.
  function plot(v) {
    const {rows, ticks, labels, lines, fmt, mark, bars, ids} = v, n=rows.length;
    const y = val => 100-(val-ticks[0])*100/(ticks.at(-1)-ticks[0]);
    const x = i => tick(i,n);
    const grid = ticks.map(t=>`<div class="rp-grid" style="top:${y(t)}%"><span>${fmt(t)}</span></div>`).join("");
    const axis = labels.map(([i,label],k)=>`<span data-step="${i}" class="${k%2?"rp-minor":""}" style="left:${x(i)}%">${label}</span>`).join("");
    const curves = lines.map(([k,values,stairs])=>{
      let d="";
      values.forEach((a,i)=>{
        if (a==null) return;
        const u=x(i),w=y(a);
        if(i===0||values[i-1]==null) d+=`M${u} ${w}l0.02 0`;
        else d+=stairs?`H${u}V${w}`:`L${u} ${w}`;
      });
      return `<path d="${d}" fill="none" vector-effect="non-scaling-stroke" stroke="${tone[k]}" stroke-linecap="round" stroke-linejoin="round" stroke-width="${n>100?1.45:2.3}"/>`;
    }).join("");
    const columns = bars ? bars.map((a,i)=>`<div class="rp-bar ${i===v.focus?"rp-peak":""}" style="left:${x(i)}%;height:${100-y(a)}%;width:${58/n}%">
      ${i===v.focus?`<b>${num(a,2)}</b>`:""}</div>`).join("") : "";
    const strip = ids?`<div class="rp-strip">${ids.map(id=>`<span class="${hues(id)}">${glyph(id,23)}<b>${code(id)}</b></span>`).join("")}</div>`:"";
    const marker = mark?`<div class="rp-mark" style="left:${x(mark.i)}%"><b>${mark.text}</b></div>`:"";
    return `<div class="rp-figure ${n>100?"rp-dense":""} ${ids?"rp-coded":"rp-prices-plot"}">
      <div class="rp-track" data-act="rp-point"><div class="rp-chart">
      ${grid}<div class="rp-band"></div>${columns}${marker}
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${curves}</svg>
      <div class="rp-cursor">${lines.map(([k])=>`<i style="color:${tone[k]}"></i>`).join("")}</div>
      </div>${strip}<div class="rp-axis">${axis}</div></div></div>`;
  }

  function controls(v) {
    const button = (what,icon,title) => `<button class="btn icon small" data-act="rp-${what}" aria-label="${title}">${ic(icon)}</button>`;
    return `<div class="rp-controls">
      <div class="row">${button("prev","prev","前一步")}${button("play","play","播放")}${button("next","next","后一步")}</div>
      <input type="range" min="0" max="${v.rows.length-1}" value="${v.i}" step="1" aria-label="选择复盘时刻">
      <output></output></div>`;
  }

  function render(v) {
    v.host.innerHTML=`<div class="rp-page">${pageTop(v.a)}
      <div class="stack">${v.top}
        <div class="rp-stage">
          <section class="card rp-main">
            <div class="cardtop"><div><h2>${v.title}</h2><div class="rp-legend">${v.legend}</div></div>${v.options}</div>
            ${plot(v)}${controls(v)}
            <div class="rp-readout"></div>
          </section>
          <aside class="card rp-side" aria-live="polite"></aside>
        </div>
        ${v.lower}
      </div></div>`;
    $(".rp-controls input",v.host).oninput=e=>seek(+e.target.value);
    const picker=$("#rp-sampling",v.host);
    if(picker) {
      picker.value=v.phase||"0";
      picker.onchange=()=>{
        v.phase=picker.value;
        $("#rp-venues",v.host).innerHTML=venueRows(v.cross,v.phase);
      };
      picker.onchange();
    }
    update(v);
  }
  function update(v) {
    const {host,rows,i,ticks,lines} = v;
    const n=rows.length, x=tick(i,n), row=rows[i];
    const band=$(".rp-band",host), cursor=$(".rp-cursor",host);
    band.style.left=cursor.style.left=x+"%";
    band.style.width=(100/n)+"%";
    $$(".rp-cursor i",host).forEach((c,j)=>{
      const val=lines[j][1][i];
      c.hidden=val==null;
      c.style.bottom=100*(val-ticks[0])/(ticks.at(-1)-ticks[0])+"%";
    });
    $$(".rp-strip>span",host).forEach((el,j)=>el.classList.toggle("rp-now",i===j));
    $$(".rp-bar",host).forEach((el,j)=>el.classList.toggle("rp-ahead",j>i));
    const display=v.read(row,i);
    $$(".rp-axis span",host).forEach(el=>el.classList.toggle("rp-selected",+el.dataset.step===i));
    $(".rp-side",host).innerHTML=display.side;
    $(".rp-readout",host).innerHTML=display.row;
    $(".rp-controls output",host).textContent=display.clock;
    const input=$(".rp-controls input",host);
    input.value=i;
    input.setAttribute("aria-valuetext",display.clock);
    $('[data-act="rp-prev"]',host).disabled=i===0;
    $('[data-act="rp-next"]',host).disabled=i===n-1;
    $$('[data-act="rp-jump"]',host).forEach(el=>el.setAttribute("aria-pressed",+el.dataset.id===i));
  }
  function playButton(v) {
    const btn=$('[data-act="rp-play"]',v.host);
    btn.setAttribute("aria-label",v.timer?"暂停":"播放");
    btn.innerHTML=ic(v.timer?"stop":"play");
  }
  function stop(v) {
    if (!v.timer) return;
    clearInterval(v.timer); v.timer=null;
    playButton(v);
  }
  function seek(i,auto=false) {
    const v=view;
    if (!auto||i>=v.rows.length-1) stop(v);
    v.i=clamp(i,0,v.rows.length-1);
    update(v);
  }
  action("rp-prev",()=>seek(view.i-1));
  action("rp-next",()=>seek(view.i+1));
  action("rp-jump",k=>seek(+k));
  action("rp-point",(_,el,e)=>{
    const rect=el.getBoundingClientRect();
    seek(Math.floor((e.clientX-rect.left)/rect.width*view.rows.length));
  });
  action("rp-play",()=>{
    const v=view;
    if(v.timer){stop(v);return;}
    if(v.i===v.rows.length-1)seek(0);
    v.timer=setInterval(()=>seek(v.i+1,true),v.rows.length>100?140:v.a==="FIL"?550:1350);
    playButton(v);
  });
  action("rp-info",()=>{stop(view);popup(view.a+" · 读法与来源",view.info);});
  action("rp-csv",()=>{stop(view);S.csv(view.name+".csv",view.csv);});


  // Match the first entrance to the most intense observed bin in each event.
  function interventionTable(data,includeDate=false) {
    return `<div class="scroll"><table aria-label="余段 CRPS，单位 bp，越低越好"><thead>
      <tr><th>${includeDate?"起报 · 读至":"读到"}</th><th>仅 I</th><th>I P D</th><th>I P D W</th><th>加入 W 后</th></tr>
      </thead><tbody>${data.map(r=>{
        const diff=r.ipdw-r.ipd;
        const label=includeDate?`${r.asset} ${stamp(r.origin).slice(0,16)} · ${hm(r.through)}`:r.asset+" "+hm(r.through)+`<small>${date(r.through)} · I${r.peak}</small>`;
        return `<tr><td>${label}</td><td>${num(r.i,2)}</td><td>${num(r.ipd,2)}</td><td>${num(r.ipdw,2)}</td>
        <td class="${diff>0?"neg":"pos"}">${Q.sign(diff,2)}</td></tr>`;
      }).join("")}</tbody></table></div>`;
  }
  function interventions(v,d) {
    const subset=v.inc.interventions.filter(r=>r.origin===d.origin||r.asset==="KAVA");
    const selected=subset.filter(r=>r.relative===1);
    return `<section class="card rp-ablation"><div class="cardtop">
      <div><h2>认出冲击后，行为词 W 还帮了多少？</h2>
      <p class="meta">同一网络，改变新读到的真实分量。余段分布误差 CRPS，单位 bp，越低越好。</p></div>
      <button class="btn small" data-act="rp-all">全部干预 ${ic("next",14)}</button></div>
      ${interventionTable(selected)}
      <div class="rp-verdict">${ic("split",17)}<span>
      两例都取刚读到本小时最高强度档的时刻。BTC 误差继续下降，KAVA 反而上升。
      未提供的分量由模型按条件抽样。本实验聚焦增量信息注入响应，独立删词重训对照见实验室模块。</span></div>
      </section>`;
  }
  action("rp-all",()=>{
    stop(view);
    popup("首跳前后 · 余段分布误差",
      `<p>从各自起报时刻开始，依次只提供观测到的强度 I，补上节奏 P 和方向 D，再补上行为 W。没有给出的分量由模型按条件生成。下表列出这三轮计算过的全部干预时刻，各行的剩余目标不同，只在行内比较。</p>
      ${interventionTable(view.inc.interventions,true)}
      <p>最后一列以未四舍五入的数值相减。负值表示补读 W 后 CRPS 下降。上表呈现该三轮极端冲击时刻的逐段干预明细，跨期总体效果见多月汇总评估。</p>
      ${doc("experiments/diagnosis/results/prefixes.csv","逐时刻原始表")}`,{class:"large"});
  });

  function btc(v,k) {
    const {btc:old,contrast:c}=v.inc, d=old[k], peak=d.steps[d.peak], rows=d.steps.slice(1);
    const upper=peak.codes[0], focus=rows.indexOf(peak);
    const header=`<section class="card rp-source">
      <div><div class="row">${chip("旧版实时记录","warn")}<span class="meta">${date(d.origin)}</span></div>
      <h2>两次低估，同一次冲击</h2><p>两轮实测都超过预报的第 90 百分位（P90），计分区间重叠 55 分钟。</p></div>
      <div class="rp-rounds">${old.map((r,i)=>`<button data-act="rp-origin" data-id="${i}" aria-pressed="${i===k}">
        <span class="between"><b>${hm(r.origin)} 起报</b><i></i></span>
        <span>旧版 P90 <strong>${num(r.checks.archived_p90,2)}</strong><small>bp</small></span>
        <span>实测 <b>${bp(r.actual,2)}</b></span>
      </button>`).join("")}</div></section>`;
    const ending=hm(d.origin+3900);
    const read=(s,i)=>{
      // Prefix j means j completed blocks, including the first unscored buffer.
      const p=d.prefixes[s.slot+1], left=(rows.length-i-1)*5;
      const clock=hm(s.end);
      const meters=[
        ["原路径 P90",p.remaining_unconditioned_q90,3],
        ["更新后 P90",p.remaining_reforecast_q90,0],
        ["剩余实测",p.remaining_actual,2]
      ];
      const ceiling=Math.max(...meters.map(t=>t[1]));
      const crps=help("CRPS 衡量整条预测分布与实测的偏差，越低越好。这里只比较同一时刻、同一个剩余窗口的两种预测。");
      return {clock,
        row:`<div class="row">${namedWord(s.codes[3])} <b>I${s.codes[0]} · P${s.codes[1]} · D${s.codes[2]}</b></div>
        <div>${hm(s.end-300)}–${clock}　<span>实测 <b>${bp(s.block,2)}</b>，起报 P90 <b>${bp(s.free_q90,2)}</b></span></div>`,
        side:`<div class="between"><h3>${left?`余下 ${left} 分钟`:"本轮已结算"}</h3>${chip(left?clock+"–"+ending:"计分结束")}</div>`+
        (left?`<div class="rp-big accent">${num(p.remaining_reforecast_q90,2)}<small>bp</small></div>
          <p class="meta">读到 ${clock} 后，剩余波动的 P90</p>
          <div class="rp-meters">${meters.map(([label,n,j])=>`<div>${pair(label,bp(n,2))}
            <span><i style="width:${100*n/ceiling}%;background:${tone[j]}"></i></span></div>`).join("")}</div>
          ${pair("分布误差 CRPS "+crps,num(p.remaining_unconditioned_crps,2)+" → "+num(p.remaining_reforecast_crps,2))}
          <p class="rp-note">${i<focus?"模型还没看到峰值段。淡色柱显示随后实测，只供核对。":i===focus?
          "模型读到了突升才上调预报。刚才的跳动不计入余段实测。":"再读一段，计分终点不变。同一时刻内可直接比较余段分布误差。"}</p>`:
          `<div class="rp-big">${num(d.actual,2)}<small>bp</small></div><p class="meta">${timeRange(d.origin)} 实测小时波动</p>
          <div class="rp-meters">${pair("旧版实时 P90",bp(d.checks.archived_p90,2))}
          ${pair("新版起报 P90",bp(d.baseline.q90,2))}</div>
          <p class="rp-note">没有剩余区间。回到冲击前后，可以比较模型当时对剩余波动的两种判断。</p>
          <button class="btn small" data-act="rp-jump" data-id="${focus-1}">${ic("replay",15)}回到冲击前</button>`)};
    };
    const lower=`<section class="card rp-probe">
      <div class="cardtop"><h2>新版低估，卡在哪一步？</h2><span class="meta">${hm(d.origin)} 起报 · 整小时 ${timeRange(d.origin)}</span></div>
      <div class="rp-stats">
        ${stat("自由续写 · P90",bp(d.baseline.q90,2),"从历史生成未来 12 段")}
        ${stat("只换连续读出 · P90",bp(d.latent.q90,2),"固定生成的词，保留分档前的幅度")}
        ${stat("给出真实强度档 · P90",bp(d.oracle.q90,2),"注入真实强度档，用于检验词表幅度表达上限","accent")}
        ${stat("实际波动",bp(d.actual,2),"同一小时的 15 秒成交末价")}
      </div>
      <div class="rp-verdict">${ic("bolt",17)}<span><b>幅度能还原，模型却很少生成这个状态。</b>
      读到 ${hm(peak.end-300)} 时，下一段进入 I${upper} 或更高档的估计概率只有 ${pc(peak.true_prefix.reach,5)}。
      9 月有 ${num(peak.n_support)} 个同档样本，解码范围 ${num(peak.min_value,2)}–${bp(peak.max_value,2)}，覆盖了实测的 ${bp(peak.block,2)}。</span></div>
    </section>
    ${interventions(v,d)}
    <details class="rp-detail"><summary>跨资产表达边界：看 KAVA 的极端跨所案例</summary>
    <p>${stamp(c.origin).slice(0,16)} 起报的 KAVA，峰值档 I${c.i} 在 9 月只找到 ${c.n} 个样本。即使给出真实强度序列，按表能还原的最低小时波动仍有 ${bp(c.minimum,2)}，已高于实测 ${bp(c.actual,2)}。可见低频极值档位下，读出表覆盖范围也会影响还原上限。</p></details>
    ${foot("新版逐段重放用于定位状态生成与读出环节的误差来源，与旧版实时记录并列呈现。","experiments/diagnosis/README.md","诊断原文")}`;
    const csv=[["origin_bjt","old_realtime_p90_bp","actual_hour_bp","new_replay_p90_bp","end_bjt","I","P","D","W","actual_5min_bp","initial_p90_5min_bp","minutes_left","initial_p90_left_bp","updated_p90_left_bp","actual_left_bp","crps_initial_left","crps_updated_left","crps_true_i","crps_true_ipd"],
      ...old.flatMap(r=>r.steps.slice(1).map(s=>{
        const p=r.prefixes[s.slot+1];
        return [stamp(r.origin),r.checks.archived_p90,r.actual,r.baseline.q90,stamp(s.end),...s.codes,s.block,s.free_q90,
          5*(12-s.slot),p.remaining_unconditioned_q90,p.remaining_reforecast_q90,p.remaining_actual,p.remaining_unconditioned_crps,p.remaining_reforecast_crps,p.only_i_crps,p.only_ipd_crps];
      }))];
    const info=`<h3>先分清两套模型</h3>
      <p>只有顶部两张卡片的旧版 P90 是起报时真的登记过的预报。新版用当时可见的 24 小时行情重新运行，三组训练权重各生成 1,024 条路径。起报后先留 5 分钟缓冲，再计一小时。P90 指模型认为有九成概率不超过的数值。波动为 15 秒对数收益平方和开方，1 bp 是万分之一。</p>
      <h3>点击一个五分钟段</h3>
      <p>柱子展示完整实测，折线展示新版在起报时对各段的 P90。每个词由强度 I、节奏 P、方向 D 和行为 W 组成。图标是词的示意，实际编码在图下。选中一段后，只给模型补到该段末尾的真实词，后续实测留作核对。</p>
      <p>右侧把起报时生成的路径截到同一剩余区间，再与补读后续写的分布比较。各自对整段计算波动后取 P90（非各段分位简单相加）。注入真实 I 序列的还原实验用于测定词表的幅度表达能力。</p>
      <h3>峰值档能代表整体预警能力吗？</h3>
      <p>本页复盘已发生的典型冲击过程，峰值档位依结算序列标注。起报时模型对 12 段至少一次进入 I${upper} 及以上的估计概率约 ${pc(d.baseline.entry_anywhere,3)}，该数值刻画模型对极端状态的先验权重分布。主图补读整套词。下方实验另行区分补读哪些分量。</p>
      <div class="row wrap">${doc("experiments/diagnosis/results/audit.json","原始诊断")}${doc("experiments/diagnosis/results/prefixes.csv","逐时刻")}${doc("experiments/diagnosis/results/steps.csv","逐词")}</div>`;
    Object.assign(v,{rows,top:header,focus,i:focus,title:`新版逐段重放 · ${hm(d.origin)} 起报`,lower,read,csv,name:"BTC-replay",info,
      legend:legend(0,"单段实测",true)+legend(2,"冲击段",true)+legend(3,"起报时的单段 P90")+"<span>bp</span>",
      options:segment([[focus-1,"冲击前"],[focus,"读完冲击"]],focus,"rp-jump","关键时刻"),
      ticks:[0,30,60,90,120],fmt:String,bars:rows.map(s=>s.block),lines:[[3,rows.map(s=>s.free_q90)]],
      ids:rows.map(s=>s.codes[3]),labels:rows.map((s,i)=>[i,hm(s.end)])});
  }
  action("rp-origin",k=>{stop(view);btc(view,+k);render(view);});


  function venueRows(c,mode) {
    const value = venue => mode==="vwap"?venue.rv_vwap:mode==="exclude"?venue.rv_no_low:mode==="0"?venue.rv:venue.rv_phase[+mode];
    const a=value(c.Binance), b=value(c.Bybit);
    return `<div class="rp-stats">
      ${stat("Binance",bp(a,2),"小时涨跌 "+pc(c.Binance.ret,2))}
      ${stat("Bybit",bp(b,2),"小时涨跌 "+pc(c.Bybit.ret,2))}
      ${stat("两所波动比",num(a/b,2)+" 倍","Binance ÷ Bybit","accent")}
    </div>`;
  }
  function fil(v,mode) {
    const c=v.cross, {Binance:b,Bybit:z,peak_gap:g}=c;
    const {seconds,closes}=v.inc.fil;
    const focus=eventTime(c,g.most), j=seconds.findIndex(s=>s[0]===focus);
    const wide=mode==="hour", near=mode==="near";
    const rows=wide?closes:near?seconds.slice(j-15,j+16):seconds;
    const i=wide?rows.findIndex(s=>s[0]>focus):near?15:j;
    const read=(s,k)=>{
      const [t,a,an,aq,d,dn,dq]=s;
      const ratio=a&&d?num(a/d,3):"—";
      const price=x=>x==null?"无成交":num(x,5);
      return {clock:second(t),
        row:`<div class="row">${legend(0,"Binance")}<b>${price(a)}</b></div><div class="row">${legend(1,"Bybit")}<b>${price(d)}</b></div><span>USDT / FIL</span>`,
        side:`<div class="between"><h3>两所价格比</h3>${chip(second(t))}</div>
          <div class="rp-big accent">${ratio}${a&&d?"<small>倍</small>":""}</div>
          <div class="meta">Binance ÷ Bybit · ${wide?"15 秒末价":"每秒成交量加权均价"}</div>
          <div class="rp-prices"><div><span></span><b>${legend(0,"Binance")}</b><b>${legend(1,"Bybit")}</b></div>
          <div><span>${wide?"末价":"均价"}</span><b>${price(a)}</b><b>${price(d)}</b></div>
          <div><span>成交笔数</span><b>${num(an)}</b><b>${num(dn)}</b></div>
          <div><span>金额 USDT</span><b>${num(aq)}</b><b>${num(dq)}</b></div></div>
          <p class="rp-note">${wide?"每段以末尾时刻标记。空段沿用上次末价。":
          k===i?"这是选定五分钟内两所相对价差最大的一秒。均价反映该秒实际发生的成交流，跨所对比需结合同步盘口深度理解。":
          !a||!d?"至少一所没有成交，这一秒无法比较价格。":"每秒均价按成交量加权计算，呈现双所微观成交价差分布。"}</p>
          <button class="btn small" data-act="rp-pin" ${k===i&&near?"disabled":""}>${ic("target",15)}定位最大价差秒</button>
        `};
    };
    const top=`<section class="rp-intro"><div><div class="row">${chip("极端案例")}<span class="meta">${date(c.origin)} · ${timeRange(c.origin)}</span></div>
      <h2>同一小时，两所都跌了约三成，Binance 波动却是 Bybit 的 ${num(b.rv/z.rv,2)} 倍</h2>
      <p>Binance 与 Bybit 现货逐笔成交。先看价差最大的那一秒，再检查这一个小时。</p></div></section>`;
    const lower=`<section class="card rp-probe">
      <div class="cardtop"><h2>去掉最低一笔，波动还这么大吗？</h2>
      <select aria-label="改变小时波动的采样口径" id="rp-sampling">
        <option value="0">原始 15 秒末价</option>
        <option value="exclude">删去各所最低一笔</option>
        <option value="vwap">15 秒成交量加权均价</option>
        <optgroup label="移动中间采样时点">${Array.from({length:14},(_,i)=>`<option value="${i+1}">末价偏移 +${i+1} 秒</option>`).join("")}</optgroup>
      </select></div>
      <div id="rp-venues" aria-live="polite">${venueRows(c,"0")}</div>
      <div class="rp-verdict">${ic("fingerprint",17)}<span>Binance 最低一笔为 <b>${num(b.low.price,3)} USDT</b>，成交金额仅 ${num(b.low.q,2)} USDT。
      它没有落在 15 秒末价上，删除后原读数不变。只移动采样时点，读数就从 ${num(Math.min(...b.rv_phase))} 到 ${bp(Math.max(...b.rv_phase),0)} 不等。</span></div>
    </section>
    ${notes([["真正拉大波动的是反复跳价",`${hm(seconds[0][0])}–${hm(seconds[0][0]+300)} 贡献 Binance 整小时收益平方和的 ${pc(b.focus.rv_share,2)}。这一段成交价至少 2 USDT 的有 ${num(b.focus.at_least_2.n)} 笔，Bybit 最高仅 ${num(z.focus.high,3)}。`],
      ["两所的偏差有多普遍？",`同一段有 ${g.seconds} 秒两所均有成交，其中 ${g.over10} 秒均价差超过 Bybit 均价的 10%。选择「5 分钟」可以检查全部自然秒。`],
      ["只报越线概率，漏了多少？",`起报时，历史波动档加行为词给出的越线概率为 ${pc(c.p,2)}。实测波动高达警戒线的 ${num(v.port.actual_bp/v.port.gate_bp,2)} 倍，具体数值只适用于 Binance 的这套口径。`]])}
    ${foot("选取自年度样本中实测波动相对警戒线的峰值时段，与原模型 Binance 口径对应。","experiments/portfolio/cross/README.md","逐笔复核")}`;
    const info=`<h3>价格和波动用不同的时钟</h3>
      <p>五分钟取 Binance 实测波动最大的时段。31 秒围绕其中两所加权均价对数差绝对值最大的一秒展开。秒级曲线标出每秒的开始时刻，缺失交易留空。一小时曲线标出 15 秒段的结束时刻，无成交则沿用末价。</p>
      <h3>怎样复算</h3>
      <p>下方比较使用同一小时、各自交易所的成交，15 秒对数收益平方和开方后乘 10,000。改变采样相位只移动小时内部的分割点，保留两端。改用成交量加权均价时，空段沿用上次标记。</p>
      <p>Binance 低点成交编号 ${b.low.id}，${second(eventTime(c,b.low.time))} 这一秒内一笔成交 ${num(b.low.qty,2)} FIL，下一笔已到 ${num(b.after.price,3)} USDT。该笔成交展示了瞬时流动性冲击与连续盘口报价的差异。</p>
      <div class="row wrap">${doc("experiments/portfolio/cross/ticks.csv","极值成交")}${doc("experiments/portfolio/cross/bars.csv","15 秒明细")}${doc("experiments/portfolio/cross/seconds.csv","逐秒均价")}${doc("experiments/portfolio/cross/sources.csv","日档校验")}</div>`;
    const labels=(near?[0,5,10,15,20,25,30]:wide?[19,59,99,139,179,219]:[0,60,120,180,240])
      .map(k=>[k,near?second(rows[k][0]).slice(6)+" 秒":hm(rows[k][0])]);
    const csv=[[wide?"end_bjt":"start_bjt",...["Binance","Bybit"].flatMap(q=>[q+(wide?"_close":"_vwap"),q+"_count",q+"_usdt"])],
      ...rows.map(row=>[stamp(row[0]),...row.slice(1)])];
    Object.assign(v,{rows,top,lower,i,read,info,csv,name:"FIL-"+mode,labels,
      title:wide?"15 秒末价":"逐秒均价 · "+hm(rows[0][0])+" 起",legend:legend(0,"Binance")+legend(1,"Bybit")+"<span>USDT / FIL</span>"+(wide?"":"<span>断点无成交</span>"),
      options:segment([["near","31 秒"],["five","5 分钟"],["hour","1 小时"]],mode,"rp-mode","观察窗口"),
      ticks:near?[0,.5,1,1.5,2]:[0,.7,1.4,2.1,2.8],fmt:y=>num(y,1),lines:[[0,rows.map(s=>s[1])],[1,rows.map(s=>s[4])]]});
  }
  action("rp-mode",k=>{stop(view);fil(view,k);render(view);});
  action("rp-pin",()=>{stop(view);fil(view,"near");render(view);});


  function portal(v) {
    const c=v.cross, event=v.port, rows=event.steps.filter(s=>s.offset>=0&&s.offset<=65);
    const jump=eventTime(c,c.Binance.minus20.first), bybit=eventTime(c,c.Bybit.minus20.first);
    const mark={i:(jump-c.origin)/300,text:second(jump)+" 跌 20%"};
    const i=rows.findIndex(r=>r.t>jump), seen=rows[i], prior=rows[i-1], lag=Math.round(seen.t-jump);
    const top=`<section class="rp-intro"><div><div class="row">${chip("典型案例")}<span class="meta">${date(c.origin)} · PORTAL / USDT</span></div>
      <h2>价格已跌两成，${lag} 秒后才报高风险</h2>
      <p>越线概率从 ${pc(prior.pW,2)} 升到 ${pc(seen.pW,2)} 时，预测窗口已移至 ${timeRange(seen.t)}。</p></div></section>`;
    const read=(s,k)=>{
      const clock=hm(s.t);
      return {clock,
        row:`<div class="row">${namedWord(s.W)} <b>R${s.R}</b> <span>上小时波动 / 警戒线 ${num(s.prev,2)} 倍</span></div>
          <div>${s.archived?"整点历史档":"五分钟重放"}</div>`,
        side:`<div class="between"><h3>${clock} 的越线概率</h3>${chip(k<i?"下跌前":"下跌后",k<i?"":"warn")}</div>
          <div class="rp-big accent">${pc(s.pW,2)}</div>
          <div class="meta">R + W · 预测 ${timeRange(s.t)}</div>
          <div class="rp-prices">${pair("只看波动档 R",pc(s.pR,2))}
            ${pair("加入 W 的变化",Q.pp(s.pW-s.pR,2))}
            ${pair("波动警戒线",bp(event.gate_bp,2))}
            ${pair("该窗口实测 / 警戒线",num(s.future,2)+" 倍")}</div>
          <p class="rp-note">${s.t+300<=jump?"这次下跌发生在该轮的计分窗口内。":s.t<jump?
          "此刻尚未下跌。随后的跳跌落在 5 分钟缓冲期，未计入本轮目标。":
          "下跌已经发生，新的窗口只检验之后的波动。单看历史波动档，模型也提高了概率。"}</p>`};
    };
    const timeline=[[hm(c.origin),"整点历史预测",`R + W 报 ${pc(rows[0].pW,2)}，Transformer 直接预测为 ${pc(v.alarm.signals["T-W"].p,2)}。`],
      [hm(prior.t),"跳跌前最后一次重放",`R + W 报 ${pc(prior.pW,2)}。五分钟后才进入本轮计分区间。`],
      [millis(jump),"Binance 首次跌到八成",`相对计分起点 ${hm(c.origin+300)} 前最后一笔成交。`],
      [millis(bybit),"Bybit 也跌到八成",`基准成交早于窗口起点 ${num(c.Bybit.age,2)} 秒。两所时钟未校准。`],
      [hm(seen.t),"重放读到跳跌",`只看 R 报 ${pc(seen.pR,2)}，加入 W 后报 ${pc(seen.pW,2)}。`]];
    const lower=`<section class="card"><div class="cardtop"><h2>先看交易时间，再看预测时间</h2><span class="meta">${date(c.origin)} · 北京时间</span></div>
      <div class="rp-timeline">${timeline.map(([time,title,text],k)=>`<div class="${[2,3].includes(k)?"rp-event":""}"><time>${time}</time><b>${title}</b><span>${text}</span></div>`).join("")}</div></section>
      ${foot("选取自 12 月实测波动倍数峰值时段。整点取自历史归档预测，其余五分钟节点按当时可见成交实时重算。","experiments/portfolio/cross/README.md","逐笔时间轴")}`;
    const info=`<h3>这两条线预测什么？</h3>
      <p>按上一小时波动分成 32 档 R，再加入最后一个五分钟行为词 W。用历史样本估计越线概率，低频组合向同一 R 档做经验贝叶斯收缩。越线指五分钟缓冲后的一个小时，15 秒实现波动超过 ${bp(event.gate_bp,2)}。价格跌两成只是定位冲击的标记。</p>
      <p>两条线均来自查表。时间轴另列 Transformer 直接输出的整点概率。整点按历史档，其余时刻固定词典和参数逐步重算，阶梯线表示新一轮之前沿用上一读数。实测按每轮各自的新窗口计算。</p>
      <h3>两所成交如何比？</h3>
      <p>以各所 ${hm(c.origin+300)} 之前最近一笔成交价为 100%。两所均在一分钟内跌至 80% 以下，呈现高度同步的流动性冲击特征（具体毫秒时序受各所时间精度与流动性差异影响）。观察窗口内 Binance 涨跌 ${pc(c.Binance.ret,2)}，Bybit 涨跌 ${pc(c.Bybit.ret,2)}。</p>
      <div class="row wrap">${doc("experiments/portfolio/results/cases.json","历史预测")}${doc("experiments/portfolio/cross/ticks.csv","逐笔时间戳")}${doc("experiments/alarm/results/cases.json","整点模型")}</div>`;
    const csv=[["origin_bjt","source","R","W","R_probability","R_W_probability","target_start_bjt","target_end_bjt","gate_bp","realized_over_gate","binance_minus20_bjt","bybit_minus20_bjt"],
      ...rows.map(s=>[stamp(s.t),s.archived?"archive":"replay",s.R,s.W,s.pR,s.pW,stamp(s.t+300),stamp(s.t+3900),event.gate_bp,s.future,date(jump)+" "+millis(jump),date(bybit)+" "+millis(bybit)])];
    Object.assign(v,{rows,i,mark,lower,top,read,info,csv,name:"PORTAL-replay",
      title:"每五分钟重算越线概率",legend:legend(0,"波动档 R + 行为词 W")+legend(1,"只用 R"),
      options:segment([[i-1,"下跌前"],[i,"下跌后"]],i,"rp-jump","关键时刻"),
      ticks:[0,.25,.5,.75,1],fmt:y=>pc(y,0),lines:[[1,rows.map(s=>s.pR),true],[0,rows.map(s=>s.pW),true]],
      ids:rows.map(s=>s.W),labels:rows.map((s,i)=>[i,hm(s.t)])});
  }
  Q.views.replay=async (opt,host,valid)=>{
    const [cases,inc]=await Promise.all([S.file("cases"),S.file("incident")]);
    if(!valid())return;
    const a=tabs.some(([k])=>k===opt.case)?opt.case:"BTC";
    const find=z=>z.cases.find(e=>e.asset===a);
    const v=view={a,host,inc,port:find(cases.portfolio),cross:find(cases.cross),alarm:find(cases.alarms)};
    if(a==="BTC") btc(v,0);
    else if(a==="FIL") fil(v,"near");
    else portal(v);
    render(v);
    Q.keys=e=>{
      if(e.key==="ArrowRight"||e.key==="ArrowLeft"){
        e.preventDefault();seek(v.i+(e.key==="ArrowRight"?1:-1));
      }
    };
    Q.unmount=()=>{stop(v);view=null;};
  };
})();

