/* Threshold-specific value of the same hours. The band is joint over both
   calendars, 99 grid points, four comparisons and both calibration choices. */
(()=>{
  "use strict";
  const {S,$,num,sign,segment,doc,action,tip,ic,link,tone,clamp,loader,popup}=Q;
  const pairs={
    main:["组合 对 连续 X","完整行情在手，多问一套行为读者。X 占四分之三，另一套占四分之一。"],
    word:["组合 对 去词组合","两套都运行，只把第二套重训成去词读者。"],
    ratio:["组合 对 强度组合","相同位数，第二套只发专为相对波动训练的档号。"],
    tape:["短码加词 对 去词","只发强度、节奏、位移，或每天再发 180 字节的行为词。两边各训练一套读者。"]
  };
  const labels={transfer:"同期另抽 · 30 个市场",prior:"更早十个月 · 14 个市场"};
  const colors={transfer:"#374fcd",prior:"#087768"};
  const columns=Object.keys(labels);
  const money=(x,n=3)=>sign(x,n);
  const amount=(x,n)=>`<strong class="${tone(x)}">${money(x,n)}</strong>`;
  const path=pts=>pts.map(([x,y],i)=>(i?"L":"M")+x.toFixed(2)+","+y.toFixed(2)).join("");
  let state;
  const current=(s,d)=>d.panels[s.stage][s.pair];
  function graph(s,g){
    const d=s.data[g],rows=current(s,d).lines,col=colors[g],w=540,h=255;
    const x=c=>54+c*4.7,y=v=>13+202*(1-(v-s.lo)/(s.hi-s.lo));
    const central=rows.map(r=>[x(r.price),y(r.net)]);
    const bounds=[...rows.map(r=>[x(r.price),y(r.net+d.halfwidth)]),...rows.slice().reverse().map(r=>[x(r.price),y(r.net-d.halfwidth)])];
    const axes=Array.from({length:5},(_,j)=>{
      const v=s.lo+j*(s.hi-s.lo)/4;
      return `<path d="M54 ${y(v)}H524" fill="none" stroke="#e2e7ef"/><text text-anchor="end" x="45" y="${y(v)+4}">${num(v,2)}</text>`;
    }).join("");
    return `<section class="card cx-panel"><header class="between wrap"><h2>${labels[g]}</h2><span>${num(d.n)} 个市场小时</span></header>
    <div class="cx-net" id="cx-value-${g}"></div>
    <svg xmlns="http://www.w3.org/2000/svg" data-chart="${g}" class="cx-plot" viewBox="0 0 ${w} ${h}" role="img" aria-label="核查价格与每千个市场小时的净增益。淡色带是同时带">
      ${axes}
      ${[1,20,40,60,80,99].map(p=>`<text x="${x(p)}" y="240" text-anchor="middle">${p}%</text>`).join("")}
      <path d="${path(bounds)}Z" fill="${col}" opacity=".115"/>
      <path d="M54 ${y(0)}H524" stroke="#728198" stroke-width="1.3"/>
      <path d="${path(central)}" fill="none" stroke-width="2" stroke-linejoin="round" stroke="${col}"/>
      <g id="cx-marker-${g}"></g></svg>
      <footer id="cx-actions-${g}"></footer></section>`;
  }
  function showPrice(s){
    const c=s.price/100;
    $("#cx-price").value=s.price;
    $("#cx-display").textContent=s.price+"%";
    $("#cx-rate").textContent="命中一次可抵 "+num(1/c,2)+" 次核查";
    for(const g of columns){
      const d=s.data[g],r=current(s,d).lines[s.price-1];
      const x=54+s.price*4.7,y=13+202*(1-(r.net-s.lo)/(s.hi-s.lo));
      $("#cx-marker-"+g).innerHTML=`<path d="M${x} 13V215" stroke="#2a3956" stroke-dasharray="4,4"/>
        <circle cx="${x}" cy="${y}" r="5.5" fill="${colors[g]}" stroke="white" stroke-width="2.2"/>`;
      $("#cx-value-"+g).innerHTML=`<div>${amount(r.net)}<span>每千市场小时</span></div>
        <div><span>单点区间　[${money(r.ci[0])}, ${money(r.ci[1])}]</span>
        <span>同时带　　[${money(r.net-d.halfwidth)}, ${money(r.net+d.halfwidth)}]</span></div>`;
      const total=r.hits-r.extra*c;
      $("#cx-actions-"+g).innerHTML=`<div><span>提醒改变</span><b>${num(r.changes)}</b></div>
        <div><span>多查</span><b>${sign(r.extra,0)}</b></div>
        <div><span>多命中</span><b>${sign(r.hits,0)}</b></div>
        <div><span>累计净省</span>${amount(total,2)}</div>
        <div>${sign(r.hits,0)} − (${sign(r.extra,0)} × ${num(c,2)}) = ${sign(total,2)} 个可避免损失单位</div>`;
    }
    for(const el of s.host.querySelectorAll('[data-act="cx-price"]'))el.setAttribute("aria-pressed",String(+el.dataset.id===s.price));
  }
  function change(val,save=false){
    const s=state;s.price=clamp(Math.round(+val),1,99);showPrice(s);
    if(save)history.replaceState(null,"",url(s));
  }
  function url(s,options={}){
    return link("shift",{view:"curve",pair:s.pair,stage:s.stage,price:s.price,...options});
  }
  function paint(s){
    const all=columns.flatMap(g=>{const d=s.data[g];return current(s,d).lines.flatMap(r=>[r.net+d.halfwidth,r.net-d.halfwidth]);});
    s.lo=Math.floor(4*Math.min(...all))/4;s.hi=Math.ceil(4*Math.max(...all))/4;
    s.host.innerHTML=`<div class="cx-view"><header class="page-head">
    <div><h1>从概率校准到决策收益</h1><p>把一次及时命中能避免的损失记为 1。一次核查花多少，达到同样的概率就派人。</p></div>
    <div class="row wrap"><a class="btn" href="#shift?group=transfer&pair=${s.pair==="tape"?"base":s.pair==="word"?"blend":"mix"}">${ic("next",14)}自设核查规则</a>
    <button class="btn" data-act="cx-help">${ic("help")}怎么看</button>
    <a class="btn" download href="experiments/prior/value/curves.csv">${ic("download",15)}整表</a></div></header>
    <section class="card cx-controls">
      <div class="between wrap">${segment(Object.entries(pairs).map(([k,a])=>[k,a[0]]),s.pair,"cx-pair","对照")}
      ${segment([["raw","原始报告"],["online","逐日校准"]],s.stage,"cx-stage","校准")}</div>
      <p>${pairs[s.pair][1]} ${s.stage==="online"?"两边分别用每天零点前已结算的历史校准。":""}</p>
      <div class="cx-slider"><div>一次核查的价格 <b id="cx-display"></b></div><input type="range" aria-label="核查价格占一次可避免损失的百分比" id="cx-price" min="1" max="99" step="1">
        <div class="row">${[10,20,40,60,80].map(v=>`<button data-act="cx-price" data-id="${v}">${v}%</button>`).join("")}</div></div>
      <div class="between wrap cx-key"><span id="cx-rate"></span><div><i></i>每千市场小时的净增益　<em></em>同时带约 95%</div></div>
    </section>
    <div class="cx-columns">${columns.map(g=>graph(s,g)).join("")}</div>
    <section class="card cx-area">
      <div class="between wrap"><h2>哪些价格贡献了概率分数的变化？</h2>${doc("experiments/prior/value/README.md","研究结果")}</div>
      <p>净增益曲线下有正负的面积，乘 2 就是 Brier 差。下表将其折成每十万次预测的总分，直接从概率精确积分。正数表示相对对照降低误差。</p>
      <div class="scroll"><table><thead><tr><th>核查价格</th><th>0 – 10%</th><th>10 – 20%</th><th>20 – 50%</th><th>50 – 80%</th><th>80 – 100%</th><th>合计</th></tr></thead>
        <tbody>${columns.map(g=>{
          const row=current(s,s.data[g]);
          return `<tr><td>${labels[g]}</td>${row.parts.map(r=>`<td>${amount(r.area*1e5,2)}</td>`).join("")}<td>${amount(row.brier*1e5,2)}</td></tr>`;
        }).join("")}</tbody></table></div>
      <div class="cardfoot">各整点按独立决策窗口计价，展示不同成本比下的理论净增益曲线。${doc("experiments/episodes/冷却.md","合并连续提醒")}</div>
    </section></div>`;
    showPrice(s);
    const slider=$("#cx-price");
    slider.oninput=()=>change(slider.value);slider.onchange=()=>change(slider.value,true);
    for(const el of s.host.querySelectorAll(".cx-plot")){
      const choose=e=>{const r=el.getBoundingClientRect();change(((e.clientX-r.left)*540/r.width-54)/4.7,true);};
      el.addEventListener("click",choose);
    }
  }
  action("cx-price",v=>change(v,true));
  action("cx-pair",k=>{location.hash=url(state,{pair:k});});
  action("cx-stage",k=>{location.hash=url(state,{stage:k});});
  action("cx-help",()=>popup("从分数到决策",`<div class="prose">
    <h3>同一条 20% 提醒线</h3><p>如果核查一次花 1，命中后少损失 5，价格就是 1 ÷ 5 = 20%。一次新增真提醒值 0.8 个可避免损失单位，新增误报亏 0.2。以核查为单位则是 +4 或 −1。</p>
    <h3>浅色带考虑了挑选价格</h3><p>单点区间对应预先设定的单个核查成本比。浅色同时带联合覆盖两批历史、四项对照、两种校准及每个整数百分点（按整截面七天块重抽）。当同时带包含零时，表示在全局多重覆盖下差异未达显著。</p>
    <h3>为什么有些价格差别很大</h3><p>当两套预报都超过价格或都不到价格，动作相同，净增益为零。分数改善等于所有价格下的净增益面积乘 2，可结合实际业务的核查成本区间重点解读对应片段。</p>
    <p>20% 对应典型核查成本示例，60% 用于展示高成本区间的形态对比。</p>${doc("experiments/prior/value/读法.md","积分与同时带公式")}</div>`));
  Q.curves=async(opt,host,valid)=>{
    host.innerHTML=loader("读入两批市场的核查价格");
    const data=await S.file("curves");if(!valid())return;
    state={data,host,pair:Object.hasOwn(pairs,opt.pair)?opt.pair:"main",stage:opt.stage==="online"?"online":"raw",
      price:clamp(Math.round(+opt.price)||20,1,99)};
    paint(state);
  };
})();
