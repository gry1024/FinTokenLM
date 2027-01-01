/* Paired test intervals and all named markets. All effects are relative Brier reductions in percent. */
(() => {
  "use strict";
  const {doc,pc,chip,esc,tone,num,sign,ic,$}=Q;
  const {sections,top,interval,pct,kpi,route,opts,changed}=Q.value;
  const glossary={
    T0:["去词重训","只给波动强度、成交节奏、净位移及单跳标记。"],
    W:["原行为词","按已训练的 66 个未来事件概率聚为 32 类。"],
    S:["历史形态","只看已发生的成交，聚成 32 类。"],
    C:["手工码","改价次数八档，成交加速四档。"],
    D:["监督树","按相同训练标签学出一棵 32 叶的树。"],
    R:["专用波动档","只为一小时相对波动预测分档。"],
    V:["改训词","让学词和聚类的权重更贴近单词评分。"],
    E:["剩余信息","先让只见 I、P、D 的模型模仿原编码器，再把二者的概率差分组。"],
    X:["连续输入","直接读 64 个连续特征，保留相同历史尺度。"],
    XW:["连续加词","连续输入中另给每段历史一个 W 编号。"],
    XE:["连续加 E","连续输入中另给每段历史一个 E 编号。"],
    M:["两份预报","连续输入的概率占 75%，加行为词的序列概率占 25%。"],
    M0:["去词组合","同样的固定比例，第二份概率改成去词重训。"]
  };
  const names={
    "W/T0":"给回行为词","W/S":"换掉形态聚类","W/C":"换掉手工码","W/D":"换掉监督树","W/R":"换掉波动档",
    "V/W":"改成 V","E/W":"改成 E","XW/X":"连续输入加 W","XE/X":"连续输入加 E","M/X":"再听一份预报","M/M0":"组合中给回词"
  };
  const lab=(k)=>k.split("/").join(" / ");
  const win=(x)=>x>0?"pos":x<0?"neg":"";
  function forest(s,g,key){
    const list=Object.keys(names);
    const max=Math.max(...list.flatMap(k=>g.pairs[k].ci.map(Math.abs)),0.01)*1.12;
    const at=v=>50+50*v/max;
    const lines=list.map(k=>{
      const p=g.pairs[k],[low,hi]=p.ci,cls=low>0?"positive":hi<0?"negative":"uncertain";
      return `<a class="ab-arm ${cls}" href="${route(s,{pair:k})}" ${key===k?'aria-current="true"':""}
        title="${lab(k)}　95% 配对区间 ${interval(low,hi)}">
        <span>${names[k]}</span><small>${lab(k)}</small>
        <span class="ab-plot"><i style="left:${at(low)}%;width:${at(hi)-at(low)}%"></i><b style="left:${at(p.percent)}%"></b></span>
        <strong>${pct(p.percent,2)}</strong></a>`;
    }).join("");
    return `<article class="card"><div class="cardtop"><h2>换一种输入或读法</h2><span class="meta">相对误差降幅</span></div>
      <div class="v-inner"><div class="ab-arm ab-head"><span>切换对比</span><small>候选 / 对照</small>
      <div><span>低于对照</span><span>0</span><span>优于对照</span></div><span>降幅</span></div>${lines}
      <p>点代表 Brier 降幅，线是 95% 周块配对区间。竖线处是零。颜色只看所选样本，灰线表示差异未达显著。右侧判定还要求通过多重比较校正。</p></div></article>`;
  }
  function detail(s,r,key,joint){
    const p=r.pairs[key], [a,b]=key.split("/"), nmonths=r.meta.months.length;
    const check=joint[key], verdict=check.improves?(s.g==="summer"?"四个月合计改善":"两批均改善"):check.declines?(s.g==="summer"?"四个月合计低于对照":"两批均低于对照"):"待进一步检验";
    const cells=Object.entries(p.by_market);
    const active=Object.hasOwn(p.by_market,s.opt.sym)?s.opt.sym:cells[0][0];
    const z=p.by_market[active],label=key=>`<b>${key}　${glossary[key][0]}</b><span>${glossary[key][1]}</span>`;
    const maxi=Math.max(0.01,...p.monthly.map(Math.abs));
    const bars=p.monthly.map((v,j)=>`<div title="${r.meta.months[j]}  ${pct(v,3)}">
       <span class="ab-amount" style="${v>0?"bottom":"top"}:${52+Math.abs(v)*35/maxi}%">${sign(v,1)}</span><i class="${win(v)}" style="height:${Math.abs(v)*35/maxi}%;bottom:${v>0?50:50+35*v/maxi}%"></i><small>${r.meta.months[j].slice(5)}</small></div>`).join("");
    return `<article class="card">
      <div class="cardtop"><h2>${names[key]}　<small>${lab(key)}</small></h2>${chip(verdict,check.improves?"good":"")}</div>
      <div class="v-inner">
        <div class="v-facts">
          ${kpi("误差降幅",pct(p.percent),interval(...p.ci),tone(p.percent))}
          ${kpi("改善市场",p.wins+" / "+p.assets,"月份 "+p.monthly.filter(x=>x>0).length+" / "+nmonths)}
          ${kpi("实际越线",num(r.meta.events),num(r.meta.n)+" 市场小时")}
        </div>
        <div class="ab-who"><div>${label(a)}<strong>${num(p.model,7)}</strong></div><div>${label(b)}<strong>${num(p.reference,7)}</strong></div></div>
        <p>${s.g==="summer"?"本批单独校正 11 项":"年度 A、B 先取较大的 p，再校正 11 项"}，Holm p = ${num(check.holm,5)}。${s.g==="summer"?"判定基于四个月合并区间。":"两批区间同处零右侧且 Holm p < 0.05 判定为稳定改善。"}</p>
        <div class="between wrap ab-title"><b>逐月降幅 / %</b><span class="meta">${r.meta.months[0]} – ${r.meta.months.at(-1)} UTC</span></div>
        <div class="ab-months">${bars}</div>
        <div class="between wrap ab-title"><b>回到一个市场</b><select aria-label="单个交易对" id="ab-name">${opts(Object.fromEntries(cells.map(([name,q])=>[name,name+"　"+pct(q.gain,2)])),active)}</select></div>
        <p><b>${esc(active)}</b>　在 ${num(z.n)} 个整点里越线 ${num(z.events)} 次。两份误差分别为 ${num(z.model/z.n,6)} 与 ${num(z.reference/z.n,6)}。${z.gain!=null?"变化 "+pct(z.gain,2)+"。":""}</p>
      </div></article>`;
  }
  sections.alphabet=s=>{
    const hasSummer=Boolean(s.data.summer);
    if(!hasSummer&&s.g==="summer")s.g="late";
    const data=s.g==="summer"?s.data.summer:s.data.alphabet;
    const r=data.groups[s.g],key=Object.hasOwn(names,s.opt.pair)?s.opt.pair:"W/T0";
    s.picker={late:"新市场 A　2025.08 – 2026.07",first:"新市场 B　2024.08 – 2025.07",...(hasSummer?{summer:"固定 7 月版　2026.08 – 11"}:{})};
    const head=top(s,"只给词号，还能学会它的含义吗？","仅保留离散词号（不附带词义向量与辅助续写目标），检验纯行为词表在独立重训下对下一小时波动越线的表征增益。",doc("experiments/alphabet/README.md","实验与结果"));
    const x=r.pairs[key],forecast=x.next_gain;
    s.host.innerHTML=`<div class="sig v ab">${head}<div class="v-grid">${forest(s,r,key)}${detail(s,r,key,data.joint)}</div>
     <div class="v-tail"><span>三个种子各自的降幅　${x.seed_gains.map(v=>pct(v,2)).join("　·　")}</span>
     <span>${forecast==null?"组合只比较越线概率":"下一组强度、节奏、位移的负对数似然降幅　"+pct(forecast,3)}</span>
     ${doc(s.g==="summer"?"experiments/alphabet/summer/换时间也换交易对.md":"experiments/alphabet/方案.md","原始判据")}</div></div>`;
    $("#ab-name").onchange=e=>changed(s,{sym:e.target.value});
  };
})();
