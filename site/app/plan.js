/* Pick a real alarm, allocate time, then reveal all twelve rolling checks.
 * D is the final high reading, not necessarily the first return below the line. */
(() => {
  "use strict";
  const {S, $, esc, stamp, hm, num, pc, sign, ic, code, range, link, tip, segment, doc, action, popup, records, loader}=Q;
  const methods={
    v1_word:"续写 · 加 W",v1_base:"续写 · 去词",
    direct_word:"小时 · 加 W",direct_base:"小时 · 去词",direct_raw:"小时 · 连续 X",
    direct_ratio:"小时 · 相对波动档",direct_candle:"小时 · 分钟 K 线",
    gru_word:"同解码 · 加 W",gru_base:"同解码 · 去词",gru_raw:"同解码 · 连续 X",
    gru_shape:"同解码 · 形态",gru_soft:"同解码 · 连续向量",table:"历史条件表",all:"全程监测"};
  const pairs={v1:["v1_word","v1_base"],direct:["direct_word","direct_base"],gru:["gru_word","gru_base"]};
  const family=[["v1","原版续写"],["direct","直接小时概率"],["gru","统一解码"]];
  const calcols=["v1_word","v1_base","gru_word","gru_base","gru_raw","direct_word","direct_base","direct_raw"];
  const checkpoints=range(12);
  const limit=(s)=>1/(1+s.ratio);
  const statement=(x)=>x==null?"—":sign(x,3);
  const paint=x=>x>0?"pos":x<0?"neg":"";
  const url=(s,extra)=>link("lab",{tab:"recovery",view:"plan",group:s.group,run:s.run,row:s.i,mode:s.mode,ratio:s.ratio,...extra});
  let state;
  function curve(s,k,i){
    if(s.mode==="cal")return Array.from(s.cal["q__"+k].subarray(12*i,12*i+12),x=>x/1e4);
    const scale=k==="table"?1:384;
    return Array.from(s.raw[k].subarray(12*i,12*i+12),x=>x/scale);
  }
  function plan(s,k,i){
    if(k==="all")return 60;
    if(s.mode==="cal")return s.cal[k][i];
    const scale=k==="table"?1:384;
    let result=0;
    for(let j=12*i;j<12*(i+1);j++)result+=5*(s.raw[k][j]/scale>limit(s)+1e-10);
    return result;
  }
  function initial(s){
    // Only use time, asset and predicted plans to select the first contrasting example.
    const d=s.raw, [a,b]=pairs[s.run];
    let first=0, gap=-1;
    for(let i=0;i<d.n;i++){
      const x=Math.abs(plan(s,a,i)-plan(s,b,i));
      if(x>gap||x===gap&&(d.t[i]<d.t[first]||d.t[i]===d.t[first]&&d.asset[i]<d.asset[first])){
        gap=x;first=i;
      }
    }
    return first;
  }
  function guide(){
    popup("从 384 条情景评估持续时长",`<div class="prose">
      <h3>如何确定监测时长？</h3>
      <p>起报时，刚过去一小时的波动已越线。先预留五分钟缓冲。从下一次五分钟检查开始，每次回看一小时。如果第 2 和第 7 次越线、后续回落，则预计需从缓冲结束起持续监测 35 分钟；观察窗口上限为 60 分钟。</p>
      <h3>每一格的百分数怎么算</h3>
      <p>原版续写生成 384 条路径。先在每条路径里找最后一次越线的位置 D，再看有几条 D 落在本格或之后。这 12 个概率只会持平或降低。某一格本身没越线，后面仍可能再次越线。</p>
      <h3>哪些时段已经躲不开</h3>
      <p>即使之后再也没有价格变化，刚才的大跳也会暂时留在一小时滚动窗内。用精确的已知波动算出这个下限，所有模型共用。短码本身无法还原精确下限，需要发送端多给四位。</p>
      <h3>决策规则</h3>
      <p>多计一分钟成本为 1，低估一分钟成本为 4；当该时刻及后续仍越线的概率高于 20% 时延长监测。校准版每天零点仅学习已到期的反馈，直接小时模型也据此从终点概率估算中间各格。原始路径模式支持自定义代价比例。</p>
      <p>默认展示当前设置下两版预计时长分歧最显著的一轮（按时间和名单顺序打破平局），整体统计汇总见下方表格。</p>
      <p>${doc("experiments/recovery/README.md","原始生成器")}　${doc("experiments/recovery/schedule/预设.md","校准和评估规则")}</p>
      </div>`);
  }
  function quotes(s){
    const {i,raw:d}=s,t=d.t[i];
    let norm=0;
    const bars=checkpoints.map(j=>{const x=d.past[12*i+j];norm+=x*x;return x;});
    const m=d.months.indexOf(stamp(t,0).slice(0,7));
    return `<div class="pl-observation">
      <div><span class="meta">刚才一小时</span><b>${num(Math.sqrt(norm),2)} <small>倍警戒线</small></b>
        <span class="meta">持续下限 ${5*d.lower[i]} 分钟</span></div>
      <div class="pl-past" aria-label="最近十二个五分钟行为">${bars.map((x,j)=>{
        const start=48*i+4*j,[a,b,c,id]=d.ids.subarray(start,start+4),time=hm(t+300*(j-11)),k=128*m+4*id;
        const text=`${time}　I${a} P${b} D${c}　${code(id)}<br>五分钟波动为警戒线的 ${pc(x,2)}<br>当月词心预测相对波动放大概率 ${pc(d.profile[k])}`;
        return `<button class="pl-glyph" data-id="${j}" data-act="pl-word" aria-label="${time} ${code(id)}" ${tip(text.replaceAll("<br>","，"))}>
          <span><i style="height:${Math.max(2,100*x/Math.max(...bars))}%"></i></span><strong>${code(id)}</strong>
          <small>${time}</small></button>`;}).join("")}
      </div></div>`;
  }
  function sample(s){
    const {i,raw:d}=s,t=d.t[i],a=d.asset[i];
    const symbol=d.assets[a],list=s.byAsset.get(a);
    const k=list.indexOf(i);
    const other=s.show?"收起实况":"揭晓 12 次检查";
    const mode=s.mode==="cal";
    $("#pl-sample").innerHTML=`<div class="between wrap bgt-pickers">
      <div class="row wrap"><select id="pl-asset" aria-label="市场">${Array.from(s.byAsset.keys()).sort((x,y)=>d.assets[x].localeCompare(d.assets[y])).map(x=>`<option value="${x}" ${x===a?"selected":""}>${esc(d.assets[x])} · ${num(s.byAsset.get(x).length)} 次</option>`).join("")}</select>
      <div class="row"><button class="iconbtn" aria-label="上一次报警" data-act="pl-step" data-id="-1" ${k?"":"disabled"}>${ic("prev",16)}</button>
      <select id="pl-date" aria-label="历史起报">${list.map(r=>`<option value="${r}" ${r===i?"selected":""}>${stamp(d.t[r]).slice(0,16)}</option>`).join("")}</select>
      <button class="iconbtn" aria-label="下一次报警" data-act="pl-step" data-id="1" ${k<list.length-1?"":"disabled"}>${ic("next",16)}</button></div>
      <button class="lnk" data-act="pl-first" ${tip("按预计持续时长分歧排序，并列取最早时刻。")}>最大分歧</button></div>
      <div class="row wrap">${segment(family.filter(([x])=>mode||x!=="direct"),s.run,"pl-run","模型类型")} <button class="btn ${s.show?"":"primary"}" data-act="pl-reveal">${ic(s.show?"hide":"eye",17)}${other}</button></div></div>
      ${quotes(s)}
      <div class="pl-operator between wrap">
       <div class="row wrap"><strong>预计监测至 <b id="pl-until">${hm(t+300+60*s.you)}</b></strong>
       <input type="range" aria-label="监测时长" id="pl-you" value="${s.you}" min="0" step="5" max="60">
       <span id="pl-time">${s.you} 分钟</span></div>
       <span class="meta">${hm(t+300)} 缓冲结束　·　每五分钟检查　·　${hm(t+3900)} 截止</span>
      </div>
      <div class="pl-scroll"><div id="pl-grid"></div></div>
      <div class="pl-message" id="pl-message"></div>`;
    $("#pl-you").oninput=e=>{s.you=+e.target.value;
      $("#pl-until").textContent=hm(t+300+60*s.you);$("#pl-time").textContent=s.you+" 分钟";timeline(s);};
    $("#pl-date").onchange=e=>select(s,+e.target.value);
    $("#pl-asset").onchange=e=>{
      const all=s.byAsset.get(+e.target.value);
      select(s,all.reduce((a,b)=>Math.abs(d.t[a]-t)<=Math.abs(d.t[b]-t)?a:b));
    };
    timeline(s);
    history.replaceState(null,"",url(s));
  }
  function loss(s,dt){return Math.max(dt,0)+s.ratio*Math.max(-dt,0);}
  function timeline(s){
    const {i,raw:d,show}=s,t=d.t[i],a=5*d.d[i];
    const [word,base]=pairs[s.run];
    const label=s.mode==="cal"?"校准后概率":"原始路径占比";
    function timeRow(name,mins,col="",p=null){
      const cost=show?loss(s,mins-a):null;
      return `<div class="pl-row ${col}"><span>${name}</span>
         ${checkpoints.map(j=>{
           const note=p?`${hm(t+(j+2)*300)} 或以后仍越线　${pc(p[j],2)}${j<d.lower[i]?"，已知下限":""}`:hm(t+(j+2)*300);
           return `<button data-act="pl-time" data-id="${j+1}" class="${j*5<mins?"ordered":"free"} ${j<d.lower[i]?"locked":""}" ${tip(note)}>${p?pc(p[j],Math.abs(p[j]-limit(s))<.01?2:1):j*5<mins?"●":"·"}</button>`;}).join("")}
         <b>${mins}′</b><em>${cost==null?"—":num(cost,cost%1?1:0)}</em></div>`;
    }
    const ref=s.run==="gru"?"gru_raw":"direct_raw";
    const labels=checkpoints.map(j=>`<span>${hm(t+(j+2)*300)}</span>`).join("");
    const real=checkpoints.map(j=>{const k=12*i+j,x=d.observed[k];
      return `<span class="${show&&d.active[k]?"exceeded":""}" ${show?tip(hm(t+(j+2)*300)+"　滚动波动 / 警戒线　"+num(x,4)):""}>${show?num(x,2):"—"}</span>`;}).join("");
    $("#pl-grid").innerHTML=`<div class="pl-row pl-hours"><span>${label}</span>${labels}<b>时长</b><em>代价</em></div>
      ${timeRow("我的监测时长",s.you,"pl-mine")}
      ${timeRow(methods[word],plan(s,word,i),"pl-word",curve(s,word,i))}
      ${timeRow(methods[base],plan(s,base,i),"pl-other",curve(s,base,i))}
      ${s.mode==="cal"||s.run==="gru"?timeRow(methods[ref],plan(s,ref,i),"pl-cont",curve(s,ref,i)):""}
      <div class="pl-row pl-actual"><span>实况 / 警戒线</span>${real}<b>${show?a+"′":"—"}</b><em></em></div>`;
    const lost=s.you-a;
    const who=lost<0?`低估 ${Math.abs(lost)} 分钟`:lost>0?`多计 ${lost} 分钟`:"时长刚好";
    const why=show?`${a===0?"之后 12 次都没再越线。":`最后一次越线在 <b>${hm(t+(1+d.d[i])*300)}</b>，自缓冲结束起持续 ${a} 分钟。`}当前估计${who}，代价 <b>${num(loss(s,lost),1)}</b>。${a===60?"窗口结束时仍处高位，后续风险需继续跟踪。":""}`:
      `${s.you<5*d.lower[i]?`<strong>持续下限为 ${5*d.lower[i]} 分钟。</strong> `:""}点击任一格调整监测终点。百分数指本格或以后还会越线的概率。超过 ${pc(limit(s),1)} 的格子着色。`;
    $("#pl-message").innerHTML=`<span>${ic("info",14)}${why}</span> <span>多计 1 分钟成本 1　·　低估 1 分钟成本 ${s.ratio}</span>`;
  }
  function summary(s,k){
    if(s.mode==="cal")return s.cal.stats.models[k];
    const raw=s.raw,N=raw.n;
    let short=0,extra=0,time=0,rps=0,early_15=0;
    for(let i=0;i<N;i++){
      const actual=5*raw.d[i],planned=plan(s,k,i);
      early_15+=Number(actual-planned>=15);
      short+=Math.max(actual-planned,0);extra+=Math.max(planned-actual,0);time+=planned;
      if(k!=="all"){
        for(let j=0;j<12;j++)rps+=((raw[k][i*12+j]/(k==="table"?1:384))-(j<raw.d[i]?1:0))**2;
      }
    }
    const cost=(short*s.ratio+extra)/N;
    return {plan:time/N,short:short/N,extra:extra/N,cost,early_15,rps:k==="all"?null:rps/(12*N)};
  }
  function aggregate(s){
    const [word,base]=pairs[s.run];
    const keys=[word,base,"all",...Object.keys(methods).filter(x=>![word,base,"all"].includes(x)&&(s.mode==="cal"||!x.startsWith("direct")))];
    s.models=Object.fromEntries(keys.map(k=>[k,summary(s,k)]));
    const all=s.models.all.cost, cal=s.mode==="cal";
    const diff=s.models[base].cost-s.models[word].cost;
    const detail=cal?s.cal.stats.comparisons[word+"/"+base]:null;
    const verdict=detail?`　·　95% 配对区间 [${sign(detail.ci[0],3)}, ${sign(detail.ci[1],3)}]`:"　·　自选代价，描述性结果";
    const table=keys.map(k=>{
      const line=s.models[k];
      return `<tr class="${k===word?"bgt-emphasis":""}"><td>${methods[k]}</td>
        <td>${line.rps==null?"—":num(line.rps,5)}</td>
        ${["plan","short","extra","cost"].map(j=>`<td>${num(line[j],3)}</td>`).join("")}
        <td class="${paint(all-line.cost)}">${statement(all-line.cost)}</td>
        <td>${num(line.early_15)}</td><td class="${paint(all-line.cost)}">${sign((all-line.cost)*s.raw.n,s.ratio%1?1:0)}</td></tr>`;
    }).join("");
    $("#pl-summary").innerHTML=`<div class="cardtop between wrap">
      <h2>${num(s.raw.n)} 次已越线起报 <span class="meta">每次平均</span></h2>
      <div class="row wrap"><button class="btn small" data-act="pl-csv">${ic("download",14)}导出时长评估</button>
      ${doc("experiments/recovery/README.md","原始表")}${doc("experiments/recovery/schedule/README.md","校准实验")}</div></div>
      <div class="pl-effect">${methods[word]} 相对去词，每次净省 <b class="${paint(diff)}">${statement(diff)}</b> 个单位分钟代价${verdict}<br>
      ${num(s.raw.n)} 次合计 <b class="${paint(diff)}">${sign(diff*s.raw.n,s.ratio%1?1:0)}</b>。低估 ≥15 分钟的次数从 <b>${num(s.models[base].early_15)}</b> 变为 <b>${num(s.models[word].early_15)}</b>。</div>
      <div class="scroll"><table><thead><tr><th>每次用哪个模型安排</th><th>RPS ↓</th><th>预计时长</th><th>平均低估</th><th>平均多计</th><th>加权代价 ↓</th><th>每次省</th><th>低估 ≥15 分钟（次数）</th><th>累计净省</th></tr></thead><tbody>${table}</tbody></table></div>
      <div class="cardfoot">时长以分钟计，代价按多计一分钟的成本折算。节省均相对全程监测。每个市场单独计费。${cal?"同组每天用已结算记录校准。区间按整截面七天成块重抽。":"所有检查点用原始分布。"} 
       ${s.group==="prior"?doc("experiments/prior/duration/方案.md","早期样本预案"):"当前样本用于跨模型对比分析，独立预案验证见早期样本组。"}</div>`;
  }
  function select(s,i){
    s.i=i;s.you=60;s.show=false;sample(s);
  }
  function frame(s){
    const adjusted=s.mode==="cal";
    s.host.innerHTML=`<div class="pl-page bgt">
    <header class="page-head"><div><h1>这次高波动会持续多久？</h1>
     <p>刚才一小时已越线，预留五分钟缓冲。低估一分钟的代价是多计一分钟的 ${s.ratio} 倍。</p></div>
     <div class="row wrap"><a class="btn" href="${link("lab",{tab:"recovery",group:s.group})}">${ic("prev",16)}回到退警实验</a>
     <button class="btn" data-act="pl-info">${ic("help",16)}评估规则</button></div></header>
     <div class="stack">
       <div class="between wrap bgt-pickers">
        ${segment(s.options,s.group,"pl-group","样本")}
        <div class="row wrap">${adjusted?"":`<label for="pl-ratio">低估每分钟代价</label><select id="pl-ratio">${[.5,1,2,4,9].map(x=>`<option value="${x}" ${s.ratio===x?"selected":""}>${x} 倍</option>`).join("")}</select>`}
        ${segment([["cal","逐日校准"],["raw","原始路径"]],s.mode,"pl-mode","读法")}</div>
       </div>
       <section class="card" id="pl-sample"></section>
       <section class="card" id="pl-summary"></section>
       <div class="meta">十二个 W 来自当月在用的词典。同号词跨月需要重新解释。下限来自当时已知的精确波动，单靠原短码无法恢复。${doc("experiments/recovery/read.py","逐项复算")}</div>
     </div></div>`;
    if(!adjusted)$("#pl-ratio").onchange=e=>{s.ratio=+e.target.value;frame(s);};
    sample(s);aggregate(s);
  }
  Q.schedule=async({host,valid,opt,group,options})=>{
    const mode=opt.mode==="raw"?"raw":"cal";
    const run=Object.hasOwn(pairs,opt.run)&&!(mode==="raw"&&opt.run==="direct")?opt.run:"v1";
    const s=state={host,valid,group,options,mode,run,ratio:mode==="raw"&&[.5,1,2,4,9].includes(+opt.ratio)?+opt.ratio:4,show:false,you:60};
    host.innerHTML=loader("读取当月行为词和每次警报的十二个时点");
    const cols=["t","asset","lower","d"];
    [s.raw,s.cal]=await Promise.all([
      records.read("schedule/"+group,[...cols,"past","ids","profile","active","observed",...Object.keys(methods).filter(x=>x!=="all"&&!x.startsWith("direct"))]),
      records.read("calplan/"+group,[...cols,...Object.keys(methods),...calcols.map(x=>"q__"+x)])
    ]);
    if(!valid())return;
    const r=s.raw;
    s.byAsset=new Map();
    for(let i=0;i<r.n;i++){
      const j=r.asset[i];
      if(!s.byAsset.has(j))s.byAsset.set(j,[]);
      s.byAsset.get(j).push(i);
    }
    s.i=Number.isInteger(Number(opt.row))&&+opt.row>=0&&+opt.row<r.n?Number(opt.row):initial(s);
    frame(s);
  };
  action("pl-info",guide);
  action("pl-first",()=>select(state,initial(state)));
  action("pl-group",group=>location.hash=link("lab",{tab:"recovery",group,view:"plan",mode:state.mode,run:state.run,ratio:state.ratio}));
  action("pl-step",delta=>{
    const s=state,d=s.raw,list=s.byAsset.get(d.asset[s.i]);
    select(s,list[list.indexOf(s.i)+Number(delta)]);
  });
  action("pl-mode",mode=>{
    const s=state;s.mode=mode;
    if(mode==="cal")s.ratio=4;
    else if(s.run==="direct")s.run="v1";
    frame(s);
  });
  action("pl-run",run=>{state.run=run;sample(state);aggregate(state);});
  action("pl-reveal",()=>{state.show=!state.show;sample(state);});
  action("pl-time",v=>{
    const s=state;s.you=+v*5;
    $("#pl-you").value=s.you;
    $("#pl-you").dispatchEvent(new Event("input"));
  });
  action("pl-word",v=>{
    const {raw:d,i}=state,t=d.t[i],j=+v,a=48*i+4*j;
    const [x,y,z,id]=d.ids.subarray(a,a+4),m=d.months.indexOf(stamp(t,0).slice(0,7));
    const k=m*128+4*id;
    const stats=["相对近期波动放大到约 1.3 倍以上","相对近期笔数增加到约 1.75 倍以上","最大一次跳动超过一小时波动的一半","位移向上"];
    popup(code(id)+"　"+hm(t+300*(j-11))+" 闭合",`<div class="prose"><h3>${esc(d.assets[d.asset[i]])}　I${x}　P${y}　D${z}</h3>
      <p>这五分钟的波动为警戒线的 ${pc(d.past[12*i+j],2)}。上方各柱高度按这一小时内的最大五分钟波动归一化。</p>
      <h3>${d.months[m]} UTC 词典 · 四个训练问题</h3>
      ${stats.map((name,u)=>`<p class="between"><span>${name}</span><b>${pc(d.profile[k+u],2)}</b></p>`).join("")}
      <p>中心概率刻画训练期该行为词的典型后验分布，来自 66 个事件中的四个（一小时自缓冲结束起算，比例使用平滑分母），作为表征解释参考。</p></div>`);
  });
  action("pl-csv",()=>{
    const s=state,d=s.raw,keys=Object.keys(s.models);
    const rows=[["origin_unix_seconds","asset","minimum_min","last_alarm_min","mode","short_cost",...keys.flatMap(k=>[k+"_min",k+"_cost"])]];
    for(let i=0;i<d.n;i++)rows.push([d.t[i],d.assets[d.asset[i]],d.lower[i]*5,d.d[i]*5,s.mode,s.ratio,...keys.flatMap(k=>{
      const m=plan(s,k,i);
      return [m,loss(s,m-5*d.d[i])];
    })]);
    S.csv("staffing-"+s.group+"-"+s.mode+"-"+s.ratio+".csv",rows);
  });
})();
