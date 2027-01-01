/* Re-examine the calendar and the order of the words, holding the task fixed. */
(() => {
  "use strict";
  const {S,$,ic,stamp,hm,pc,num,esc,sign,action,word,code,tip,tone,chip,doc,range,notify,link}=Q;
  const {top,route,changed,opts,vals,interval,pct,kpi,sections}=Q.value;
  const groups={transfer:"复查一　2025.08 – 2026.07",early:"复查二　2024.08 – 2025.07",prior:"复查三　2023.10 – 2024.07",late:"原市场 A　2025.08 – 2026.07",first:"原市场 B　2024.08 – 2025.07"};
  const metrics={rv5_gt1:"波动强度 · 5 分钟",n5_gt1:"成交速度 · 5 分钟",rv60_gt1:"波动强度 · 1 小时",n60_gt1:"成交速度 · 1 小时",jump5_gt_half:"单跳集中度 · 5 分钟"};
  const pairs={"W.hour/W.all":"W 整点表 对 W 原表","W.all/C.all":"W 对 C · 原表","W.hour/C.hour":"W 对 C · 整点表","W.hour/W.half":"W 整点表 对 W 半点表","W.hour/W.shift":"逐词校准 对 全体平移"};
  function clockplot(values){
    const mean=values.reduce((a,b)=>a+b,0)/12;
    const hi=Math.ceil(Math.max(...values)*20)/20;
    const w=521,h=190,y=p=>20+(hi-p)/hi*h,x=i=>44+i*39;
    const label=(x,y,t,c="#60718a",bold=430)=>`<text x="${x}" y="${y}" font-size="11.5" fill="${c}" font-weight="${bold}" text-anchor="middle">${t}</text>`;
    return `<svg class="v-graph" viewBox="0 0 ${w} 245" role="img" aria-label="按每个小时中的分钟位置比较训练期发生率">
      ${[0,.25,.5,.75,1].map(k=>`<path d="M39 ${y(k*hi)}H513" stroke="#e1e6f0" stroke-width="1"/>${label(17,y(k*hi)+4,pc(k*hi,0))}`).join("")}
      ${values.map((v,i)=>`<g><rect x="${x(i)}" y="${y(v)}" width="28" height="${210-y(v)}" rx="3" fill="${i===0?"#2951be":i===6?"#0d8275":"#a7bce8"}"/>
        ${label(x(i)+14,230,":"+pad2(5*i),i===0?"#21479f":i===6?"#09675e":"#536584",560)}
        ${label(x(i)+14,(Math.abs(y(v)-6-y(mean))<12?y(v)-18:y(v)-6),num(v*100,1),i===0?"#21479f":"#536584",i===0?620:500)}</g>`).join("")}
      <path d="M39 ${y(mean)}H513" stroke="#315176" stroke-dasharray="4 4" stroke-width="1.1"/></svg>`
  }
  const pad2=n=>String(n).padStart(2,"0");
  function clockGrid(s){
    const {g,metric}=s,d=s.data.clock,points=d.curve[metric],all=points.reduce((a,b)=>a+b,0)/12;
    const r=d.pairs.filter(k=>k.group===g&&+k.minutes===5),main=r.find(k=>k.pair==="W.hour/W.all");
    const reversal=d.reverse.filter(k=>k.group===g&&k.arm===s.arm),sub=reversal.find(x=>x.contrast==="interaction");
    const c=points[0]-all;
    const rows=Object.keys(pairs).map(key=>r.find(k=>k.pair===key));
    const sample=s.g==="first"||s.g==="late";
    const text=metric==="jump5_gt_half"?"单跳集中度超过一半。":metric.includes("60")?"留五分钟后的一小时强于前一小时。":"最初五分钟的强度或速度超过前一小时的平均水平。";
    return `<div class="v-grid">
     <section class="card">
      <div class="cardtop"><h2>训练里，整点后发生了什么</h2><select id="clock-kind" aria-label="选择时段与指标">${opts(metrics,s.metric)}</select></div>
      <div class="v-inner">
       <div class="v-facts">
        ${kpi("只看整点",pc(points[0],2),"每小时 :00")}
        ${kpi("只看半点",pc(points[6],2),"每小时 :30")}
        ${kpi("所有时点",pc(all,2),"每五分钟一次")}
       </div>
       <div class="v-chartcap"><h3>按一小时里的位置分组</h3><span>发生率，%　·　虚线为均值</span></div>
       ${clockplot(points)}
       <div class="v-equation">${text}整点与整体相差 <b>${sign(100*c,2)} 个百分点</b>。</div>
       <p>左图始终是 34 个训练月的平均。每个训练月都用它前面的两个完整月估计，各月之间有重叠。右边的检验每次只用当时的历史。</p>
      </div>
     </section>
     <section class="card">
      <div class="cardtop"><h2>整点起报，接下来五分钟</h2><span class="meta">${num(+main.n)} 条 · ${sample?"原样本":"复核组"}</span></div>
      <div class="v-inner">
       <div class="scroll"><table class="v-prices"><thead><tr><th>两种读法</th><th>降损 %</th><th>95% 区间</th></tr></thead><tbody>
         ${rows.map((x,i)=>`<tr class="${i===0?"v-first":""}"><td>${pairs[x.pair]}</td><td class="${tone(+x.drop_pct)}"><b>${sign(+x.drop_pct,3)}</b></td><td>${interval(+x.lo,+x.hi,2)}</td></tr>`).join("")}
       </tbody></table></div>
       <p>正值表示左边的 Brier 更小。W 用整点表在三批复查中都更准。和同样校准的 C 相比，六项校正后 p = 0.072。</p>
       <div class="v-chartcap"><h3>反过来，在半点再报一次</h3><select id="clock-source" aria-label="比较起报时刻用的编码">${opts({W:"行为词 W",C:"手工码 C"},s.arm)}</select></div>
       <div class="scroll"><table class="v-prices"><thead><tr><th>同一批市场</th><th>查整点表</th><th>查半点表</th><th>半点减整点</th></tr></thead><tbody>
         ${["top","half"].map((k,i)=>{
            const v=reversal.find(x=>x.contrast===k),change=+v.difference;
            return `<tr><td>${i?"半点起报":"整点起报"}</td><td class="${change>0?"pos":""}">${num(+sub[k+"_hour"],6)}</td>
             <td class="${change<0?"pos":""}">${num(+sub[k+"_half"],6)}</td><td class="${tone(change)}">${sign(change*1e5,2)}</td></tr>`
          }).join("")}
       </tbody></table></div>
       <p>格内为 Brier，差值放大十万倍。两行相减为 ${sign(+sub.difference*1e5,2)}，区间 ${interval(+sub.lo*1e5,+sub.hi*1e5,2)}。半点重新计算输入和历史水平。</p>
      </div>
     </section></div>
     <div class="v-tail"><span>实际收报时最初五分钟可能已开始。这里检验历史概率，不计入现场成绩。</span>
       <a class="lnk" target="_blank" rel="noopener" href="pocket.html#clock-W22">试用 1,408 字节的整点表 ${ic("external",15)}</a>
     </div>`;
  }
  sections.clock=s=>{
    s.picker=groups;s.g=Object.hasOwn(groups,s.opt.g)?s.opt.g:"transfer";
    s.metric=Object.hasOwn(metrics,s.opt.metric)?s.opt.metric:"rv5_gt1";
    s.arm=s.opt.arm==="C"?"C":"W";
    const head=top(s,"同一个词，几点起报重要吗？","词和交易都不动，只改变读概率的办法。先看训练期的偏差，再看新市场能否受益。",doc("experiments/meaning/clock/README.md","整点实验"));
    s.host.innerHTML=`<div class="sig v">${head}${clockGrid(s)}</div>`;
    $("#clock-kind").onchange=e=>changed(s,{metric:e.target.value});
    $("#clock-source").onchange=e=>changed(s,{arm:e.target.value});
  };
})();
