/* The historical cost table replays fixed forecasts. The second tab runs the
 * actual X and T readers on local 25-hour input windows in a web worker. */
(()=>{
  "use strict";
  const {S,D,ic,esc,$,stamp,md,num,pc,bp,sign,help,tip,segment,chip,link,action,doc,loader,popup,records,allocate}=Q;
  const {aggregate,dispatch}=allocate;
  const panels={transfer:"同期再抽 32 个",...(QData.pending?.prior?{prior:"2023 年另抽 16 个"}:{}),
    cohort:"同期 32 个",early:"早一年 16 个",client:"开发组 16 个"};
  const candidates={word:"行为词 W",base:"去词重训",shape:"同位宽形态码",ratio:"相对波动档",soft:"量化前表示"};
  const clocks=Object.keys(D.frames).map(Number).sort((a,b)=>b-a);
  const positive=x=>x>1e-8?"pos":x< -1e-8?"neg":"";
  const fmt=(n,d=0)=>n<0?"−"+num(-n,d):n===0?"0":"+"+num(n,d);
  const metric=(tag,count,note,color="")=>`<div><div class="bgt-tag">${tag}</div><b class="${color}">${count}</b><p>${note}</p></div>`;
  const options=(x,selected)=>Object.entries(x).map(([k,v])=>`<option value="${k}" ${selected===k?"selected":""}>${esc(v)}</option>`).join("");
  let state;
  function href(s,change={}){
    return link("budget",{view:s.view,group:s.group,arm:s.arm,low:s.low,fee:s.fee,t:s.t,policy:s.policy,...change});
  }
  function heading(s){
    return `<div class="page-head"><div><h1>按需复核</h1>
     <p>${s.view==="cal"?"每个 UTC 日只用已结算的历史校准。比较两套都运行，或只在连续模型接近门槛时再问一次。":"先让连续模型 X 读一遍。只有可能改变 20% 提醒时，才考虑请第二套模型再读。"}</p>
     </div><div class="row wrap">${segment([["year","历史账本"],["cal","校准后再比"],["run","现场运行 16 个市场"]],s.view,"bgt-view","选择实验")}
     <button class="btn icon" data-act="bgt-help" title="规则说明" aria-label="规则说明">${ic("help")}</button></div></div>`;
  }
  function head(s){
    return `<div class="between wrap bgt-pickers">
      <label>历史样本<select id="bgt-group">${options(panels,s.group)}</select></label>
      <label>第二套模型<select id="bgt-arm">${options(candidates,s.arm)}</select></label>
      <div class="grow"></div>
      <a href="${link("lab",{tab:"quarter",group:panels.prior&&s.group==="prior"?"prior":"transfer"})}" class="lnk">两份意见的对照 ${ic("next",14)}</a>
      <button data-act="bgt-export" class="btn small">${ic("download",15)}导出决策变化</button></div>`;
  }
  function histogram(s,d){
    const top=Math.log10(1+Math.max(...d.bins));
    const max=40;
    const bars=Array.from(d.bins,(v,i)=>{
      const h=100*Math.log10(1+v)/top,band=i===39?"39% 及以上":i+"% 到 "+(i+1)+"%";
      return `<button style="height:${h}%;--selected:${v?100*d.calls[i]/v:0}%" data-act="bgt-bin" data-id="${i}" 
         aria-label="${band}，${v} 次" ${tip("X 报 "+band+" · 共 "+num(v)+" 次，追问 "+num(d.calls[i])+" 次")}></button>`;
    }).join("");
    return `<div class="bgt-spectrum"><div class="bgt-bars">${bars}
         <i class="bgt-edge" style="left:${100*s.low/max}%"><span>${s.low}%</span></i>
         <i class="bgt-edge stop" style="left:66.666666%"><span>26.67%</span></i>
         <i class="bgt-mark" ${tip("概率达到 20% 触发核查")}></i>
       </div>
       <div class="bgt-axis">${[0,5,10,15,20,25,30,35,40].map((n,i)=>`<span style="left:${i*12.5}%">${i===8?"39%+":n+"%"}</span>`).join("")}</div></div>`;
  }
  function summary(s,d){
    const a=d.part;
    return metric("第二套出场",pc(d.asked/d.issued,2),num(d.asked)+" / "+num(d.issued)+" 次","accent")+
      metric("保留的提醒变化",d.changes?pc(d.kept/d.changes,d.kept===d.changes?0:1):"—",num(d.kept)+" / "+num(d.changes)+" 次",d.kept===d.changes?"pos":"")+
      metric("比 X 净多抓",fmt(a.prevented),"新抓 "+num(a.added)+"，丢掉 "+num(a.lost),positive(a.prevented))+
      metric("比 X 净节省",fmt(a.net,s.fee?2:0),s.fee?"核查单位，已扣追加推理费":"核查单位，追加推理暂按 0 计",positive(a.net));
  }
  const money=d=>num(d,Math.abs(d)<.1?5:2);
  function cost(s,d){
    const a=d.part;
    const cn=d.ci?`[ ${sign(d.ci[0],2)}, ${sign(d.ci[1],2)} ]`:"…";
    const delta=1000*a.net/d.n;
    return `<div class="bgt-notes">
      <div><span>核查增减</span><b>${fmt(a.extra)} 次</b></div>
      <div><span>每次多跑最多能花</span><b>${d.asked&&a.saving>0?money(a.saving/d.asked)+" 单位":d.asked?"没有余量":"—"}</b></div>
      <div><span>每千小时净节省</span><b class="${positive(delta)}">${sign(delta,2)}</b></div></div>
      <p class="meta">95% 区间 ${cn}。${d.ci&&d.ci[0]<0&&d.ci[1]>0?"当前成本假设下差异未达显著。":"按七天块重抽，同小时所有市场一起。"} </p>`;
  }
  function table(s,d){
    const row=(v,name,highlight=false)=>`<tr class="${highlight?"bgt-emphasis":""}">
     <td>${name}</td><td>${num(d.issued+v.ask)}</td><td>${num(v.alerts)}</td>
     <td>${num(v.hits)}</td><td>${num(v.alerts-v.hits)}</td><td>${num(v.brier,7)}</td>
     <td class="${positive(v.improvement)}">${sign(100*v.improvement,3)}%</td>
     <td class="${positive(v.net)}">${fmt(v.net,s.fee?2:0)}</td></tr>`;
    return `<div class="cardtop between wrap"><h2>三种运行方式</h2><span class="meta">${num(d.n)} 个有结局的市场小时　·　${num(d.totalEvents)} 次越线</span></div>
      <div class="scroll"><table><thead><tr><th>策略</th><th>两套合计调用</th><th>核查</th><th>命中</th><th>误报</th>
      <th>Brier ↓</th><th>相对 X 降损</th><th>净节省</th></tr></thead>
      <tbody>${row(d.x,"只读 X") + row(d.all,"每次都追问") + row(d.part,"按需追问",true)}</tbody></table></div>
      <div class="cardfoot bgt-foot">按需追问触发了 ${num(d.active)} / ${num(d.hours)} 个整点批次，单批最多 ${d.peak} 个市场。
      ${d.pending?`${d.pending} 个未结算的起报只计调用，不计命中。`:""}
      每次调用指一个交易对的一套三种子读者。批处理会影响实际耗时。${doc("experiments/prior/budget/README.md","实测耗时与同预算对照")}</div>`;
  }
  function details(s,d){
    const items=[d.gapByHour[0],d.top[0],d.top[1],d.near];
    const titles=["第一条跳过的提醒变化","第一次少损失","第一次多损失","下界外离翻转最近"];
    return `<div class="cardtop between wrap"><h2>按需触发的典型边界案例</h2>
        <span class="meta">主表按当时决定计费，下表对照全问策略。</span></div>
      <div class="scroll"><table><thead><tr>
      <th>选例方式</th><th>交易对</th><th>起报时间</th><th>X</th><th>第二套</th><th>全问</th><th>按需</th><th>实际 / 线</th><th>少花</th></tr></thead>
      <tbody>${items.map((r,j)=>r?`<tr><td>${titles[j]}</td><td><b>${esc(r.name)}</b></td><td>${stamp(r.t).slice(0,16)}</td><td>${pc(r.p,2)}</td>
        <td>${pc(r.q,2)}</td><td>${pc(r.blended,2)}</td><td>${pc(r.final,2)}${r.s?"":" · 跳过"}</td><td>${num(r.ratio,3)} ×</td>
        <td class="${positive(r.diff)}">${fmt(r.diff)}</td></tr>`:"").join("")}</tbody></table></div>
       <div class="cardfoot bgt-foot">首次节省与首次多支均按时间顺序选取，单条净省按核查与减损模型核算。${d.gapByHour.length?`下界外有 ${d.gapByHour.length} 处全问会改判。`:"本组完整保留了全问的全部改判记录。"} </div>`;
  }
  function refresh(s,finished=true){
    const d=s.stats=aggregate(s.rows,s.tail,s.arm,s.low/100,s.fee,finished);
    $("#bgt-meters").innerHTML=summary(s,d);
    $("#bgt-hist").innerHTML=histogram(s,d);
    $("#bgt-cost").innerHTML=cost(s,d);
    $("#bgt-tbl").innerHTML=table(s,d);
    $("#bgt-misses").innerHTML=details(s,d);
    $("#bgt-low-number").textContent=s.low+"%";
    $("#bgt-fee-number").textContent=num(s.fee,3);
    $("#bgt-rule").textContent=s.low===10&&s.fee===0&&s.arm==="word"?"预设规则":"自选假设";
    if(finished)history.replaceState(null,"",href(s));
  }
  async function yearly(s){
    const {host,valid,arm,group}=s;
    const rows=await records.read(group,["t","asset","y","p__raw","p__"+arm]);
    if(!valid())return;
    s.rows=rows;s.tail=QData.pending?.[group]||[];
    host.innerHTML=heading(s)+`<div class="stack bgt">${head(s)}
     <section class="card bgt-meters" id="bgt-meters"></section>
     <div class="bgt-split">
       <section class="card">
         <div class="cardtop between wrap"><h2>连续模型的风险读数与追问范围</h2><span class="chip" id="bgt-rule"></span></div>
         <div class="bgt-body">
           <div class="between wrap"><span class="meta bgt-legend"><i></i>不再算<i></i>追问第二套<i></i>20% 人工核查线</span>
             <span class="meta">纵轴按次数取对数</span></div>
           <div id="bgt-hist"></div>
           <div class="bgt-tune"><label for="bgt-low">追问下界 <strong id="bgt-low-number"></strong></label>
             <input type="range" min="0" max="20" value="${s.low}" id="bgt-low" step="1" aria-label="追问下界百分比">
             <button class="lnk" data-act="bgt-reset">恢复预设</button></div>
           <p class="meta">下界可调，上界固定为 4/15。超过该阈值后，即使第二套报 0 仍维持提醒决策，可直接跳过追问。落在两线之间时，用 ¾ X 加 ¼ 第二套概率。</p>
         </div>
       </section>
       <section class="card"><div class="cardtop between wrap"><h2>算力花得值吗？</h2><button data-act="bgt-help" class="lnk">怎么算</button></div>
        <div class="bgt-body">
         <div class="between"><label for="bgt-fee">追加一次推理的成本</label><b id="bgt-fee-number"></b></div>
         <input type="range" min="0" max="0.05" step="0.001" value="${s.fee}" id="bgt-fee" aria-label="一次额外推理花费的核查单位">
         <p class="meta">人工核查一次计 1，查到一次风险能避免 5 的损失。</p>
         <div id="bgt-cost"></div>
        </div></section>
     </div>
     <section class="card" id="bgt-tbl"></section>
     <section class="card" id="bgt-misses"></section>
     <div class="between wrap bgt-tail"><span class="meta">样本以 UTC 划月。网页时间为北京时间。滑动时按原始预测重新算账。</span>
       <a class="lnk" href="#shift?group=transfer&pair=mix">调整风险决策成本 ${ic("arrow",15)}</a></div>
    </div>`;
    $("#bgt-group").onchange=e=>location.hash=href(s,{group:e.target.value});
    $("#bgt-arm").onchange=e=>location.hash=href(s,{arm:e.target.value});
    for(const k of ["low","fee"]){
      const input=$("#bgt-"+k);
      input.oninput=()=>{
        s[k]=+input.value;
        if(s.draw)cancelAnimationFrame(s.draw);
        s.draw=requestAnimationFrame(()=>{s.draw=null;if(s.valid())refresh(s,false);});
      };
      input.onchange=()=>{
        if(s.draw)cancelAnimationFrame(s.draw);
        if(s.valid())refresh(s,true);
      };
    }
    refresh(s);
  }
  function runFrame(s){
    const frameTitle=`<div class="cardtop between wrap">
         <div class="row wrap"><h2>16 个市场的复核名单</h2><span class="meta">仅在第二套出场时生成 W</span></div>
         <button class="lnk" data-act="bgt-save" disabled id="bgt-save">${ic("download",15)}导出本轮</button></div>`;
    s.host.innerHTML=heading(s)+`<div class="stack bgt">
      <div class="between wrap bgt-pickers"><label>历史截止<select id="bgt-time">
          ${clocks.map(t=>`<option value="${t}" ${t===s.t?"selected":""}>${stamp(t).slice(0,16)}</option>`).join("")}
        </select></label>
        ${segment([["part","按需追问"],["all","全部追问"],["x","只运行 X"]],s.policy,"bgt-policy","现场运行方式")}
        <div class="grow"></div>
        <button data-act="bgt-rerun" id="bgt-rerun" class="btn">${ic("play")}重新运行</button>
        <button data-act="bgt-show" id="bgt-show" class="btn primary" disabled>${ic("eye")}揭晓行情</button>
      </div>
      <section id="bgt-progress" class="card bgt-meters"></section>
      <div id="bgt-actual" hidden></div>
      <section class="card bgt-run">
        ${frameTitle}
        <div class="scroll"><table id="bgt-run-table"></table></div>
        <div class="cardfoot bgt-foot">本次使用 12 月模型。在本机从历史输入重算，始终由加词模型给出第二份意见。<b>按需</b>的追问范围为 ${s.low}% 至 26.67%（上端不含）。
         这里不使用历史评分文件中的概率。运行时间会受浏览器和机器负载影响。
         <a class="lnk" href="${link("write",{t:s.t,a:"ATOM"})}">查看同一轮的完整续写 ${ic("arrow",14)}</a></div>
      </section>
      <div class="between wrap"><div class="meta">只运行三种子直接预测头。模型输入到 ${md(s.t)} 截止，目标是 ${md(s.t+300)} 至 ${md(s.t+3900)}。实际波动超过警戒线为一次事件。</div>
      ${doc("experiments/prior/budget/README.md","CPU 与成本分析")}</div></div>`;
    $("#bgt-time").onchange=e=>location.hash=href(s,{t:+e.target.value});
  }
  function updateRun(s){
    if(!s.valid())return;
    const list=s.list,ask=list.filter(v=>v.ask),switches=list.filter(v=>v.flip),alerts=list.filter(v=>v.final>=.2);
    const finished=list.length===D.assets.length;
    const time=list.reduce((x,v)=>x+v.xms+v.tms,0);
    $("#bgt-progress").innerHTML=metric("连续模型 X",num(list.length)+" / 16",finished?"第一轮已完成":"正在逐一读取闭合交易")+
       metric("行为模型 T",num(ask.length)+" 次","跳过 "+(list.length-ask.length)+" 次","accent")+
       metric("最终提醒",alerts.length+" 个",switches.length+" 个决定发生变化")+
       metric("模型内用时",num(time,0)+" ms","不含加载和页面绘制");
    const actual = $("#bgt-actual");
    actual.hidden=!s.reveal;
    if(s.reveal){
      const y=r=>D.answer[s.t].rv[r.i]>r.gate;
      const compare=k=>{
        const review=list.filter(r=>r[k]>=.2),hits=review.filter(y).length;
        return {n:review.length,hits,brier:list.reduce((z,r)=>z+(r[k]-y(r))**2,0)/list.length};
      };
      const x=compare("p"),result=compare("final");
      const value=5*(result.hits-x.hits)-(result.n-x.n);
      actual.innerHTML=`<div class="bgt-actual between wrap">
        <div><b>${list.filter(y).length} 个市场越线</b>　只用 X 查 ${x.n} 个，抓到 ${x.hits} 个。当前方式查 ${result.n} 个，抓到 ${result.hits} 个。</div>
        <div class="row wrap"><span>本轮 Brier　${num(x.brier,5)} → ${num(result.brier,5)}</span><span class="${positive(value)}">净节省 ${fmt(value)} 核查单位 ${help("按每次及时发现能避免 5 个核查单位的损失计算，未扣机器成本。")}</span></div>
      </div>`;
    }
    const head=`<thead><tr><th>市场</th><th>连续模型 X</th><th>最近三个词</th><th>行为模型 T</th><th>最终概率</th><th>提醒</th><th>实际波动 / 线</th></tr></thead>`;
    const ordered=[...list].sort((a,b)=>b.flip-a.flip||b.ask-a.ask||b.final-a.final);
    const body=ordered.map(r=>{
      const y=s.reveal?D.answer[s.t]?.rv[r.i]/r.gate:null;
      return `<tr class="${r.flip?"bgt-emphasis":""}"><td><a class="table-link" href="${link("write",{a:r.a,t:s.t})}">${esc(r.a)} ${ic("next",12)}</a></td>
       <td>${pc(r.p,2)}</td><td>${r.ask?`<span class="row bgt-tokens">${r.tokens.map(k=>`<a href="${link("words",{id:k})}">${Q.word(k,17)}</a>`).join("")}</span>`:`<span class="meta">跳过编码</span>`}</td>
       <td>${r.ask?pc(r.q,2):"—"}</td><td><b>${pc(r.final,2)}</b></td>
       <td>${r.flip?chip(r.final>=.2?"新增":"取消",s.reveal&&Number.isFinite(y)?((y>1)===(r.final>=.2)?"good":"warn"):""):r.final>=.2?"保留":"不查"}</td>
       <td>${Number.isFinite(y)?`<span class="${y>1?"neg":""}">${num(y,3)} ×</span>`:"—"}</td></tr>`;
    }).join("");
    $("#bgt-run-table").innerHTML=head+"<tbody>"+body+(!finished?`<tr><td colspan="7">${loader("本机正在运行 "+D.assets[list.length])}</td></tr>`:"")+"</tbody>";
    $("#bgt-rerun").disabled=!finished;$("#bgt-save").disabled=!finished;
    const reveal=$("#bgt-show");
    reveal.disabled=!finished||!D.answer[s.t];
    reveal.innerHTML=ic(s.reveal?"hide":"eye")+(s.reveal?"收起行情":D.answer[s.t]?"揭晓行情":"等待结算");
  }
  async function local(s){
    s.reveal=false;
    s.list=[];
    runFrame(s);
    updateRun(s);
    for(const [i,a] of D.assets.entries()){
      if(!s.valid())return;
      const input=await S.history(s.t,i);
      if(!s.valid())return;
      const out=await dispatch(input,s.low/100,s.policy);
      if(!s.valid())return;
      s.list.push({i,a,...out,gate:D.units[i][0]*D.gate});
      if(s.list.length%3===0||s.list.length===D.assets.length)updateRun(s);
    }
  }
  Q.views.budget=async(opt,host,valid)=>{
    const s=state={host,valid,view:["run","cal"].includes(opt.view)?opt.view:"year",
      group:Object.hasOwn(panels,opt.group)?opt.group:"transfer",
      arm:Object.hasOwn(candidates,opt.arm)?opt.arm:"word",
      low:Q.clamp(Number.isFinite(+opt.low)?Math.round(+opt.low):10,0,20),
      fee:Q.clamp(Number.isFinite(+opt.fee)?Math.round(+opt.fee*1000)/1000:0,0,.05),
      t:clocks.includes(+opt.t)?+opt.t:D.featured,
      policy:["x","all","part"].includes(opt.policy)?opt.policy:"part"};
    if(s.view==="run")return local(s);
    if(s.view==="cal")return Q.adjusted(s,opt,heading(s));
    host.innerHTML=heading(s)+loader("从逐小时预报重算");
    return yearly(s);
  };
  action("bgt-policy",policy=>location.hash=href(state,{policy}));
  action("bgt-rerun",()=>Q.reload());
  action("bgt-view",view=>{if(state.view!==view)location.hash=href(state,{view});});
  action("bgt-reset",()=>{
    const to=href(state,{low:10,fee:0,arm:"word"});
    if(location.hash===to)Q.reload();else location.hash=to;
  });
  action("bgt-show",()=>{state.reveal=!state.reveal;updateRun(state);});
  action("bgt-bin",id=>{
    if(+id>20)return;
    state.low=+id;$("#bgt-low").value=state.low;refresh(state);
  });
  action("bgt-save",()=>{
    const s=state;
    S.csv("QuantLLM-local-"+s.t+".csv",[["origin_utc_s","market","raw","called","word","probability","review","x_ms","t_ms","gate_bp","rv_bp"],
      ...s.list.map(r=>[s.t,r.a,r.p,+r.ask,r.q,r.final,+ (r.final>=.20),r.xms,r.tms,r.gate,s.reveal?D.answer[s.t]?.rv[r.i]:null])]);
  });
  action("bgt-export",()=>{
    const s=state,d=s.stats;
    S.csv("QuantLLM-"+s.group+"-"+s.arm+"-changes.csv",[["origin_utc_s","market","raw",s.arm,"full","selected","called","actual_ratio","review_saving_before_compute"],
      ...[...d.events,...d.gapByHour].sort((a,b)=>a.i-b.i).map(r=>[r.t,r.name,r.p,r.q,r.blended,r.final,+r.s,r.ratio,r.diff])]);
  });
  action("bgt-help",()=>popup("什么时候值得再问？",`<div class="prose">
    <h3>上界由公式决定</h3><p>先算 X 给出的概率 p。若调用第二套得到 q，最后采用 (3p+q)/4。p ≥ 4/15 时，即使 q = 0，结果仍达到 20%，不用追问。10% 下界在看过全问成绩后、计算按需结果前选定。若 p &lt; 10%，要新增一条提醒就需要 q &gt; 50%，可在滑块中调节下界观察覆盖率与调用量的权衡。</p>
    <h3>保住提醒和保住准确度</h3><p>“保留”统计全问会改变 X 决定的市场小时中，按需方案同样改变了多少次。决策一致率与整体概率校准度分别列示，便于综合权衡。表中 Brier 以真实的越线结果计算，较小更好。</p>
    <h3>同一批市场的账</h3><p>人工查看一次花 1，漏报损失 10，及时核查能减损一半。相对只算 X，每净多抓一次值 5，减去新增核查花费和第二套推理开销。推理费以核查成本为单位，不含训练和固定费用。每千个可结算市场小时的 95% 区间使用整截面七天时间块、浏览器本地 6,000 次重抽；浏览器重抽与归档报告使用独立随机种子。</p>
    <h3>每个页面怎样使用数据</h3><p>历史账本读取逐行保存的概率，便于重算所有对照。“现场运行”只向模型交付起报前 25 小时的输入。先用 X，进入追问范围才运行编码器和加词读者。运行时不读取任何未来交易。</p>
    <p>${doc("experiments/prior/budget/约定.md","判据全文")}　${doc("experiments/prior/budget/README.md","实测与复算")}</p></div>`));
})();
