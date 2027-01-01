/* Counterfactual risk reviews from the actual probabilities, independently of the score summaries. */
(() => {
  "use strict";
  const {S,$,ic,esc,num,sign,pc,stamp,tip,chip,segment,link,action,popup,doc,loader,clamp,tone,records}=Q;
  const panels={...(QData.pending?.prior?{prior:"更早十个月"}:{}),cohort:"同期新增 32 个",transfer:"再抽样 30 个",early:"早一年 16 个",client:"开发组 16 个",blind:"12 月留出 16 个"};
  const names={mix:"75% 连续 + 25% 加词",mix0:"75% 连续 + 25% 去词",base:"去词重训 · IPD",word:"加行为词 · IPDW",raw:"连续成交 · X",raw_word:"连续成交加 W",
    ratio:"IPD 加相对波动档",risk:"IPD 加概率档",vol:"IPD 加波动档",shape:"IPD 加形态码",candle:"分钟 K 线",soft:"IPD 加连续向量"};
  const short={mix:"混合加词",mix0:"混合去词",base:"去词版",word:"加词版",raw:"连续成交",raw_word:"连续加词",ratio:"相对波动档",risk:"概率档",vol:"波动档",shape:"形态码",candle:"分钟 K 线",soft:"连续向量"};
  const pairsets={
    base:["word","base"],mix:["mix","raw"],blend:["mix","mix0"],raw:["word","raw"],extra:["raw_word","raw"],ratio:["word","ratio"],
    shape:["word","shape"],vol:["word","vol"],risk:["word","risk"],candle:["word","candle"],soft:["word","soft"]
  };
  const kindNames=["新增命中","丢失命中","新增误报","减少误报"];
  const kindWords=["新增提醒，随后越线","取消提醒，随后越线","新增提醒，随后平静","取消提醒，随后平静"];
  const colors=["pos","neg","neg","pos"];
  let s,viewId=0;
  const combine=(a,b)=>.75*a+.25*b;
  const make=(obj,val)=>Object.entries(obj).map(([k,label])=>`<option value="${k}" ${val===k?"selected":""}>${label}</option>`).join("");
  const picker=(title,id,map,cur)=>`<label>${title}<select id="review-${id}" data-switch="${id}">${make(map,cur)}</select></label>`;
  const bounds=(v,min,max,backup)=>Number.isFinite(+v)?clamp(Math.round(+v),min,max):backup;
  const parse=opt=>({
    group:Object.hasOwn(panels,opt.group)?opt.group:"cohort",pair:Object.hasOwn(pairsets,opt.pair)?opt.pair:"base",
    effect:bounds(opt.effect,5,100,50),cost:bounds(opt.cost,1,60,10),k:bounds(opt.k,1,8,2),
    mode:opt.mode==="cap"?"cap":"line",filter:"all",offset:0,symbol:"",rows:7
  });
  const cuts=()=>s.cost*s.effect/100;
  const val=x=>num(x,Math.abs(x-Math.round(x))<1e-6?0:2);
  const change=(x,up,down,none="不变")=>x>1e-8?up+" "+val(x):x< -1e-8?down+" "+val(-x):none;
  const idlink=(opts={})=>{
    const {group,pair,mode,effect,cost,k}=s;
    return link("shift",{group,pair,mode,effect,cost,k,...opts});
  };
  function start(opt,host){
    s={...parse(opt),host};
    const compare=Object.fromEntries(Object.entries(pairsets).map(([k,[a,b]])=>[k,short[a]+" 对 "+short[b]]));
    host.innerHTML=`<div class="workbench">
      <header class="page-head">
        <div><h1>风险决策</h1><p>同一批行情下，切换模型如何优化核查触发与决策收益？</p></div>
        <div class="row wrap"><a class="btn primary" href="#shift?view=curve">${ic("stats",15)}核查价格曲线</a><a class="btn" href="#budget?group=${s.group}">${ic("split")}按需复核</a><button class="btn" data-act="work-help">${ic("help")}成本怎么算</button><a href="${link("lab",{group:s.group})}" class="btn" id="back-lab">${ic("stats")}对照实验</a><button class="btn primary" data-act="work-export" id="work-export" disabled>${ic("download")}导出分歧</button></div>
      </header>
      <section class="card work-control">
       <div class="work-line">
         ${picker("样本","group",panels,s.group)}
         ${picker("候选和对照","pair",compare,s.pair)}
         <div class="work-tabs"><span>决策触发方式</span>
         ${segment([["line","按成本定提醒线"],["cap","每小时固定名额"]],s.mode,"work-mode","复查规则")}</div>
         <button class="btn small quiet" data-act="work-reset">${ic("replay",14)}还原默认</button>
       </div>
       <div id="work-inputs"></div>
      </section>
      <div id="work-results">${loader("解开本地逐小时预报和实际行情")}</div>
      <div id="work-feed"></div>
    </div>`;
    host.onchange=e=>{
      const node=e.target;
      if(node.dataset.switch){
        const key=node.dataset.switch;s[key]=node.value;
        if(key==="symbol"){s.offset=0;feed();return;}
        s.symbol="";s.filter="all";void load(s);
      }
    };
    Q.unmount=()=>{viewId++;host.onchange=null;};
    controls();
  }
  function controls(){
    const path=s.mode==="cap";
    const slider=(key,title,min,max,step,unit)=>`<div class="work-range">
      <label for="review-${key}">${title}<b data-track="${key}">${s[key]}${unit}</b></label>
      <input type="range" name="${key}" id="review-${key}" min="${min}" max="${max}" step="${step}" value="${s[key]}" data-unit="${unit}"></div>`;
    const row=$("#work-inputs");
    row.innerHTML=slider("cost","一次越线的损失",1,60,1," 次核查")+
      slider("effect","核查能避免的损失",5,100,5,"%")+
      (path?slider("k","每个整点查看",1,8,1," 个市场"):'<div id="work-limit"></div>');
    row.oninput=e=>{
      const el=e.target;
      s[el.name]=+el.value;
      $("[data-track="+el.name+"]").textContent=el.value+el.dataset.unit;
      clearTimeout(s.defer);const local=s;
      if(!path)threshold();
      s.defer=setTimeout(()=>{if(s===local&&local.valid()&&s.records)update();},85);
    };
    if(!path)threshold();
  }
  function threshold() {
    const q=1/cuts(),limit=$("#work-limit");
    limit.innerHTML=`<span>提醒线 <span class="meta">1 ÷ (${s.cost} × ${s.effect}%)</span></span>
      <b>${q>1?"不触发":pc(q,Math.abs(100*q-Math.round(100*q))<1e-6?0:1)}</b>`;
  }
  // In capped mode allow the last issued forecast of a market that later became
  // unobservable to compete for its slot. Never give it a fabricated outcome.
  function picks(ids,rows,arm,pending,k) {
    const arr=rows["p__"+arm];
    const candidates=ids.map(i=>[i,arr[i],rows.asset[i]]);
    for(const row of pending)candidates.push([-1,row["p__"+arm],row.asset]);
    candidates.sort((a,b)=>b[1]-a[1]||a[2]-b[2]);
    const chosen=candidates.slice(0,k).map(x=>x[0]);
    return {pick:new Set(chosen.filter(x=>x>=0)),unknown:chosen.filter(x=>x<0).length};
  }
  function score(rows,opts,actionSummary,pending){
    const [alt,ref]=pairsets[opts.pair],newP=rows["p__"+alt],oldP=rows["p__"+ref];
    const {t,asset,y,n}=rows;
    const factor=opts.cost*opts.effect/100, gate=1/factor, cap=opts.mode==="cap";
    const a={checked:0,hit:0,open:0,loss:0,brier:0},b={...a},changes=[],counts=[0,0,0,0];
    const times=1+Math.round((t[n-1]-t[0])/3600);
    const cost=new Float64Array(times),weight=new Float64Array(times);
    const months=new Map();
    let events=0, used=0;
    for(let p=0;p<n;){
      const time=t[p],h=(time-t[0])/3600;
      let stop=p+1;
      while(stop<n&&t[stop]===time)stop++;
      const mon=stamp(time,0).slice(0,7);
      const bucket=months.get(mon)||{n:0,hit:0,saved:0,count:0};
      months.set(mon,bucket);
      let u,v;
      if(cap){
        const ids=Array.from({length:stop-p},(_,j)=>p+j);
        const outside=pending.get(time)||[];
        u=picks(ids,rows,alt,outside,opts.k);v=picks(ids,rows,ref,outside,opts.k);
        a.open+=u.unknown;b.open+=v.unknown;used+=outside.length;
      }
      for(let i=p;i<stop;i++){
        const yes=+(y[i]>1), next=cap?+u.pick.has(i):+(newP[i]>=gate), before=cap?+v.pick.has(i):+(oldP[i]>=gate);
        events+=yes;
        a.checked+=next;b.checked+=before;a.hit+=yes*next;b.hit+=yes*before;
        a.brier+=(newP[i]-yes)**2;b.brier+=(oldP[i]-yes)**2;
        weight[h]++;bucket.n++;
        if(next===before)continue;
        const delta=(before-next)*(1-factor*yes);
        const kind=(yes?0:2)+(next?0:1);
        cost[h]+=delta;bucket.saved+=delta;bucket.hit+=yes*(next-before);bucket.count++;
        changes.push({i,kind,symbol:rows.assets[asset[i]],t:time,a:newP[i],b:oldP[i],rv:y[i],delta});
        counts[kind]++;
      }
      p=stop;
    }
    for(const m of [a,b]){
      m.loss=m.checked+opts.cost*events-factor*m.hit;
      m.false=m.checked-m.hit;m.misses=events-m.hit;m.brier/=n;
    }
    const matches=actionSummary?.pairs[alt+"/"+ref];
    const standard=!cap&&opts.cost===10&&opts.effect===50&&matches;
    const ci=standard?matches.per1000_ci:records.interval(cost,weight);
    return {a,b,events,changes,counts,used,alt,ref,cost,months,ci,standard,gain:b.loss-a.loss,per:1000*(b.loss-a.loss)/n};
  }
  function totals(d){
    const {a,b,alt,ref,events,counts,gain,per,ci}=d;
    const hi=ci?.[0]>0,lo=ci?.[1]<0;
    const hits=a.hit-b.hit,saved=b.checked-a.checked;
    const kpi=(heading,x,detail,t)=>`<div class="work-figure"><span>${heading}</span><strong class="${tone(t)}">${x}</strong><small>${detail}</small></div>`;
    const changed=counts.reduce((sum,v)=>sum+v,0);
    const left=`<section class="card work-out">
      <header class="between wrap"><h2>${short[alt]} 相对 ${short[ref]}</h2>
      <div class="meta">${num(s.records.n)} 个已结算市场小时　·　实际越线 ${num(events)} 次</div></header>
      <div class="work-figures">
        ${kpi("核查工作量",change(saved,"少查","多查","次数相同"),num(b.checked)+" → "+num(a.checked)+" 次",saved)}
        ${kpi("发现的越线",change(hits,"多抓","少抓","次数相同"),num(b.hit)+" → "+num(a.hit)+" 次",hits)}
        ${kpi("假设总成本",change(gain,"省","多花","持平"),"以一次核查为单位",gain)}
        ${kpi("每千个市场小时净省",sign(per,2),ci?"95% 区间　"+sign(ci[0],2)+" ~ "+sign(ci[1],2):"样本时间不足",per)}
      </div>
      <div class="work-costline"><span>${ic("info",15)}</span><p>${alt==="mix"?"混合读数按连续成交占 75%、另一份意见占 25% 计算。"+(["transfer","prior"].includes(s.group)?"该批未参与权重设定。":s.group==="blind"?"覆盖 29 天短期留出窗口。":"该组为权重设定参考集，独立验证见留出组。"):""}${num(changed)} 次决定不同。${hi?"在当前假设下，配对区间支持节省。":lo?"在当前假设下，配对区间显示成本高于对照。":"区间包含零，当前成本假设下差异未达显著。"}按设定成本比折算理论净节省。${s.mode==="cap"?"两边每小时分别取概率最高的 "+s.k+" 个，不设最低概率。":""}</p></div>
    </section>`;
    const row=(arm,m,cls)=>`<tr class="${cls}"><td>${short[arm]}</td><td>${num(m.checked)}</td><td>${num(m.hit)}</td><td>${num(m.false)}</td><td>${num(m.misses)}</td><td>${val(m.loss)}</td></tr>`;
    return left+`<section class="work-checks">
      <div class="card"><div class="cardtop"><h2>决定怎么变了</h2><span class="meta">点击查看对应记录</span></div>
        <div class="work-kinds">${counts.map((n,j)=>`<button data-act="work-filter" data-id="${j}" class="${colors[j]}" ${tip(kindWords[j])}><span>${kindNames[j]}</span><i><b style="width:${100*n/Math.max(...counts,1)}%"></b></i><strong>${num(n)}</strong></button>`).join("")}</div>
      </div>
      <div class="card work-book"><div class="cardtop"><h2>两本账</h2><button class="lnk" data-act="work-month">分月看${ic("next",13)}</button></div>
        <div class="scroll"><table class="table"><thead><tr><th>模型</th><th>核查</th><th>命中</th><th>误报</th><th>漏报</th><th>成本</th></tr></thead>
        <tbody>${row(ref,b,"") + row(alt,a,"preferred")}</tbody></table></div>
        <div class="work-rule">${d.used?`未见结局的末轮参与排名。另有 ${a.open} / ${b.open} 个名额无法结算，未带进成本。`:`总成本 = 核查次数 + ${s.cost} × 实际越线 − ${val(cuts())} × 命中次数。`}</div>
      </div>
    </section>`;
  }
  const byRule=(r)=>s.filter==="all"||r.kind===+s.filter;
  function feed(){
    const {changes,alt,ref}=s.result;
    const filtered=changes.filter(r=>byRule(r)&&(!s.symbol||s.symbol===r.symbol));
    const focus=filtered.slice(s.offset,s.offset+s.rows);
    const tab=(label,k)=>`<option value="${k}" ${s.filter===String(k)?"selected":""}>${label}</option>`;
    const event=r=>`<tr><td>${stamp(r.t).slice(0,-3)}</td><td><b>${esc(r.symbol)}</b></td>
      <td>${pc(r.b,2)}</td><td>${pc(r.a,2)}</td><td>${num(r.rv,3)} ×</td>
      <td><span class="chip ${colors[r.kind]==="pos"?"good":"warn"}">${kindNames[r.kind]}</span></td>
      <td class="${tone(r.delta)}">${sign(r.delta,2)}</td>
      <td><button class="lnk" data-act="work-detail" data-id="${r.i}">核对${ic("next",13)}</button></td></tr>`;
    $("#work-feed").innerHTML=`<div class="card work-table">
      <div class="cardtop"><div class="row wrap"><h2>逐条查分歧</h2>${chip(num(filtered.length)+" 条")}</div>
        <div class="row wrap">
          <select aria-label="分歧类型" id="review-filter">${tab("全部变化","all")+kindNames.map(tab).join("")}</select>
          <select aria-label="筛选市场" data-switch="symbol">${make({"":"所有市场",...Object.fromEntries([...s.records.assets].sort().map(x=>[x,x]))},s.symbol)}</select>
        </div></div>
      <div class="scroll"><table class="table">
      <thead><tr><th>截止时间 · 北京</th><th>市场</th><th>${short[ref]}</th><th>${short[alt]}</th><th>实测 / 警戒线</th><th>动作变化</th><th>净省</th><th></th></tr></thead>
      <tbody>${focus.map(event).join("")}</tbody></table></div>
      ${!focus.length?'<div class="empty">当前条件下没有符合的记录。</div>':""}
      <div class="cardfoot"><span>按时间排序。导出保留当前筛选的全部页。</span>
      <div class="row">${filtered.length?`${num(1+s.offset)} – ${num(s.offset+focus.length)} / ${num(filtered.length)}`:""}
      <button class="btn small icon" aria-label="上一页" data-act="work-page" data-id="-1" ${s.offset?"":"disabled"}>${ic("prev",14)}</button>
      <button class="btn small icon" aria-label="下一页" data-act="work-page" data-id="1" ${s.offset+s.rows>=filtered.length?"disabled":""}>${ic("next",14)}</button></div></div>
    </div><div class="work-source">按可结算的市场小时等权。各小时的越线分别计数，持续多小时的同一次冲击会占多次。提醒门槛随成本比实时换算，模型底层概率保持固定。${s.result.standard?"沿用报告中的 6,000 次七日整组重抽区间。":"改动规则后在浏览器内固定种子，重新成组抽取 6,000 次连续七天的记录。"}
    ${doc(s.group==="prior"?"experiments/prior/README.md":s.group==="transfer"?"experiments/transfer/README.md":"data/proof/README.md","重算方法")}　${doc("experiments/decisions/README.md","每班只查一次")}　${doc("experiments/value/README.md","执行成本")}</div>`;
    s.filtered=filtered;
    $("#work-export").disabled=!filtered.length;
    $("#review-filter").onchange=e=>{s.filter=e.target.value;s.offset=0;feed();};
  }
  function update(){
    s.offset=0;
    s.result=score(s.records,s,s.summary,s.pending);
    $("#work-results").innerHTML=totals(s.result);
    feed();
    history.replaceState(null,"",idlink());
  }
  async function load(local){
    const id=++viewId;
    const {group,pair}=local,arms=pairsets[pair];
    const blended=arms.includes("mix");
    const keys=["t","asset","y","previous",...(blended?["word","base","raw"]:arms).map(x=>"p__"+x)];
    local.records=null;
    $("#work-export").disabled=true;
    $("#work-feed").innerHTML="";
    $("#work-results").innerHTML=loader("读取 "+panels[group]+"市场的整点预报");
    const [rows,research]=await Promise.all([records.read(group,keys),S.file(group==="transfer"?"transfer":"research")]);
    if(id!==viewId||!local.valid())return;
    local.summary=group==="transfer"?research.action:research.action[group];
    if(blended){
      rows.p__mix=Float64Array.from(rows.p__raw,(v,i)=>combine(v,rows.p__word[i]));
      rows.p__mix0=Float64Array.from(rows.p__raw,(v,i)=>combine(v,rows.p__base[i]));
    }
    local.records=rows;
    local.pending=new Map();
    for(const row of QData.pending?.[group]||[]){
      if(!local.pending.has(row.t))local.pending.set(row.t,[]);
      local.pending.get(row.t).push({...row,p__mix:combine(row.p__raw,row.p__word),p__mix0:combine(row.p__raw,row.p__base)});
    }
    $("#back-lab").href=link("lab",{group});
    update();
  }
  Q.views.shift=async(opt,host,valid)=>{if(opt.view==="curve")return Q.curves(opt,host,valid);start(opt,host);s.valid=valid;await load(s);};
  Q.scoreReviews=score;
  action("work-mode",mode=>{
    if(mode===s.mode)return;
    s.mode=mode;s.filter="all";s.symbol="";
    for(const el of document.querySelectorAll('[data-act="work-mode"]'))el.setAttribute("aria-pressed",el.dataset.id===mode);
    controls();if(s.records)update();
  });
  action("work-reset",()=>{if(location.hash==="#shift")Q.reload();else location.hash="#shift";});
  action("work-filter",id=>{
    s.filter=id;s.offset=0;s.symbol="";feed();
    $("#work-feed").scrollIntoView({behavior:"smooth",block:"center"});
  });
  action("work-page",dir=>{s.offset+=s.rows*Number(dir);feed();});
  action("work-month",()=>{
    popup("同一规则逐月复核",`<div class="prose"><p>月份按 UTC 截点，所有市场等权累计。正数为候选少花的核查单位。</p>
    <table class="table"><thead><tr><th>月份</th><th>市场小时</th><th>分歧</th><th>命中变化</th><th>净省</th></tr></thead><tbody>${Array.from(s.result.months).map(([m,r])=>`<tr><td>${m}</td><td>${num(r.n)}</td><td>${num(r.count)}</td><td>${sign(r.hit,0)}</td><td class="${tone(r.saved)}">${sign(r.saved,2)}</td></tr>`).join("")}</tbody></table></div>`);
  });
  action("work-detail",id=>{
    const r=s.result.changes.find(x=>x.i===+id),{alt,ref}=s.result;
    const yes=r.rv>1,c=(x,did)=>did?1+(yes?s.cost-cuts():0):yes?s.cost:0;
    const prev=r.kind%2===1;
    const row=(m,p,acted)=>`<tr><td>${names[m]}</td><td>${pc(p,3)}</td><td>${acted?"查看":"跳过"}</td><td>${num((p-(+yes))**2,5)}</td><td>${val(c(p,acted))}</td></tr>`;
    popup(r.symbol+"　"+kindNames[r.kind],`<div class="prose">
      <p>北京时间 ${stamp(r.t).slice(0,-3)} 收盘，过去一小时波动是警戒线的 ${num(s.records.previous[r.i],3)} 倍。${s.mode==="cap"?"按每小时 "+s.k+" 个名额排序。":"触发线为 "+pc(1/cuts(),3)+"。"} </p>
      <div class="scroll"><table class="table"><thead><tr><th>模型</th><th>预报概率</th><th>动作</th><th>Brier</th><th>成本</th></tr></thead>
      <tbody>${row(ref,r.b,prev)}${row(alt,r.a,!prev)}</tbody></table></div>
      <h3>使用同一份真实结局</h3><p>${stamp(r.t+300).slice(0,-3)} 至 ${stamp(r.t+3900).slice(0,-3)}，波动是警戒线的 <b>${num(r.rv,4)} 倍</b>。${yes?"发生越线":"未越线"}。核查不改变已经发生的波动，此处只估计可能避免的损失。</p>
      <div class="callout">${val(c(r.b,prev))} − ${val(c(r.a,!prev))} = <strong>${sign(r.delta,2)}</strong> 个核查单位</div>
      <p class="meta">原始行索引 ${num(r.i)}，UTC 秒 ${r.t}。${doc(s.group==="prior"?"experiments/prior/README.md":s.group==="transfer"?"experiments/transfer/README.md":"data/proof/README.md","按市场抽取原始行")}</p></div>`);
  });
  action("work-export",()=>{
    const {alt,ref}=s.result;
    const head="group,utc_unix,utc_time,asset,previous_ratio,actual_ratio,exceeded,reference,ref_p,ref_check,candidate,candidate_p,candidate_check,loss_per_event,preventable,threshold,slots,saved,record_index";
    records.download(head,s.filtered.map(r=>[s.group,r.t,stamp(r.t,0),r.symbol,s.records.previous[r.i],r.rv,+(r.rv>1),
      ref,r.b,r.kind%2,alt,r.a,1-r.kind%2,s.cost,s.effect/100,s.mode==="line"?1/cuts():"",s.mode==="cap"?s.k:"",r.delta,r.i].join(",")+"\r\n"),
      "reviews-"+s.group+"-"+alt+"-vs-"+ref+".csv");
  });
  action("work-help",()=>popup("决策收益核算说明",`<div class="prose">
    <h3>先把损失说清楚</h3>
    <p>核查一次花 1。若越线损失是 10，核查后可以避免一半，查一次最多可以省 5。当越线概率达到 1 ÷ 5，也就是 20%，预期收益才抵得上核查成本。这个规则假设概率可信、每次处置同样有效且人手足够。</p>
    <p>如果模型误报，白花 1。报对了，损失从 10 变成 5，加上核查花的 1，最后净省 4。若不报仍然越线，花 10。</p>
    <h3>固定名额约束模式</h3>
    <p>改成每小时固定名额，直接按概率从高到低选。概率相同则按最初入选顺序。所有实际事件都来自以后的行情。两份名单没变化的市场在差额里抵消。</p>
    <h3>评估口径说明</h3>
    <p>基于已结算的越线标签与可配置成本比测算决策净增益，支持按事件去重口径进一步交叉验证。</p>
    <p>${doc("experiments/decisions/README.md","去重决策方案")}　${doc("experiments/storage/README.md","传输和计算成本")}</p></div>`));
})();
