/* Explicit opt-in loopback workstation. The local ledger and the study are separate. */
(()=>{
  "use strict";
  const {S,D,W,V,$,$$,ic,esc,pad,stamp,hm,md,num,pc,bp,sign,mean,prices,word,code,hues,
    glyph,captions,chip,tip,help,segment,link,action,loader,popup,notify,doc,instruments}=Q;
  const arms=["word","base","raw","candle","soft","shape","raw_word"];
  const hms=t=>stamp(t).slice(11);
  const title='<div><h1>实时预报</h1><p>只用已收盘的行情起报。每五分钟写入一张预报，65 分钟后从交易所核对。</p></div>';
  let M;
  function preview(){
    const t=D.featured,i=D.assets.indexOf("ATOM"),d=D.frames[t],z=D.answer[t];
    return `<section class="card preview-live">
      <div class="cardtop"><h2>一张完整的预报</h2>${chip("前瞻存档","plain")}</div>
      <div class="inset">
        <div class="between wrap"><h2>ATOM / USDT</h2><span class="meta">${md(t)} 起报</span></div>
        <div class="preview-schedule">${[
          ["闭合",hm(t),"观察 25 小时的成交记录，第一小时预热，之后编码 288 个五分钟块。"],
          ["签发",hms(d.ms/1000),"加词版 "+pc(d.p.word[i],2)+"，去词版 "+pc(d.p.base[i],2)+"。两份预报一并保留。"],
          ["开始",hm(t+300),"开始计算一小时实现波动，比较事先固定的 "+bp(D.gate*D.units[i][0],2)+" 门槛。"],
          ["核对",z?hms(z.asof/1000):hm(t+3900),z?"实际 "+bp(z.rv[i],2)+"，"+(z.rv[i]>D.gate*D.units[i][0]?"越线。":"没有越线。"):"还未观察到完整结果。"]
        ].map(([n,time,body])=>`<div><i></i><div><strong>${n}　${time}</strong><p>${body}</p></div></div>`).join("")}</div>
        <a class="lnk" href="#write">打开原预报 ${ic("arrow",15)}</a>
      </div></section>`;
  }
  function offline(err){
    return `<div class="page-head">${title}${chip("离线浏览")}</div>
      <div class="live-invite"><section class="card pad prose">
        <div class="row">${ic("radar",22)}<h2>启动本机行情服务</h2></div>
        <p>新预测在自己的电脑上运行。需要访问 Binance 现货公共行情，不用账号或密钥。预测与结算记录持久化保存在本地，用于实时行情监测与情景验证。</p>
        <ol><li>进入包含 <code>app.py</code> 的项目目录。首次使用按 ${doc("docs/本机工作台.md","安装说明")} 准备 Python 环境。</li>
          <li>在终端中运行<div class="line-command"><code>python app.py</code><button data-act="copy-command" aria-label="复制启动命令">${ic("copy",17)}</button></div></li>
          <li>打开终端中显示的地址。选一个市场，点「开始监测」。首次访问需补足 25 小时行情。</li></ol>
        <div class="row wrap"><a class="btn primary" target="_blank" rel="noopener" href="http://127.0.0.1:8196/#live">打开本机工作台 ${ic("external",15)}</a>
        <a class="btn" href="#live?archived=BTC">重放 BTC</a><a class="btn" href="#live?archived=bands">查预报上下界</a><a class="btn" href="#live?archived=watch">新年持续时长记录</a><a class="btn" href="#live?archived=ASTR">重放 ASTR</a><a class="lnk" href="#audit">查阅前瞻实验</a></div>
        ${err?`<p class="meta">当前页面未连接工作台。${esc(err)}</p>`:""}
        <hr><h3>暂时不能联网</h3>
        <p>用 <a class="lnk" href="#codec?type=month">12 月留出样本</a> 任选整点，或 <a href="#codec?type=file" class="lnk">导入本地行情</a>。两种方法都能直接在浏览器里运行模型，使用历史数据。</p>
      </section>${preview()}</div>`;
  }
  action("copy-command",async()=>{
    try{await navigator.clipboard.writeText("python app.py");notify("启动命令已复制");}catch(_){notify("请复制 python app.py");}
  });
  function shell(s){
    s.host.innerHTML=`<div class="page-head">${title}
        <div class="row wrap">${doc("docs/本机工作台.md","操作说明")}
          <a class="btn" href="#live?archived=bands">区间校准</a><a class="btn" href="#live?archived=BTC">已结算样例</a><button class="btn" data-act="live-json" id="desk-out" disabled>${ic("download",15)}导出本机记录</button></div>
        </div>
        <div class="live-controls">
          <div class="row wrap"><select aria-label="监测市场" id="follow-market">${D.assets.map(a=>`<option value="${a}" ${s.a===a?"selected":""}>${a} / USDT</option>`).join("")}</select>
            <div class="row" id="live-actions"></div>
          </div>
          <div class="row wrap" id="reading-clock"></div>
        </div>
        <div id="live-banner" role="status"></div>
        <div id="live-quote" class="live-quote"></div>
        <div id="live-display"></div>
        <div id="live-records"></div>
        <div class="cardfoot packet-footer"><span>资料只保存在这台电脑，与原有的各组研究记录分开保存。退出服务会中断签发，重新打开后可补结旧账。</span>
        <a class="lnk" href="#audit">前瞻核验 ${ic("next",14)}</a></div>`;
    $("#follow-market").onchange=e=>{
      s.a=e.target.value;s.chosen=null;s.record=null;s.signature=null;
      s.stopWatch?.();$("#live-display").innerHTML="";
      redraw(s);
    };
  }
  function pane(s){
    const {a,data}=s,row=data.quotes[a],following=a===data.focus,open=!!data.focus;
    const stale=row&&Math.abs(Date.now()-row.asof)>60000;
    const live=following&&!data.error;
    const text=data.error?"获取失败":following?data.status:open?"监测 "+data.focus:data.status;
    const now=data.time/1000;
    const openCount=data.pending.length;
    const actions=following?`<button class="btn" data-act="live-stop">${ic("stop",15)}停止签发</button>`:
       `<button class="btn primary" data-act="live-go">${ic("start",15)}${open?"改为监测 "+a:"开始监测"}</button>${open?'<button class="btn" data-act="live-stop">停止签发</button>':""}`;
    if($("#live-actions").dataset.mode!==a+(data.focus||"")){
      $("#live-actions").innerHTML=actions;$("#live-actions").dataset.mode=a+(data.focus||"");
    }
    $("#reading-clock").innerHTML=`<span class="row subhead"><i class="dot ${data.error?"issue":open&&!stale?"good":"off"}"></i>${esc(text)}</span>
      ${data.time?`<span class="meta">交易所报时　${md(now)}${stamp(now).slice(16)}</span>`:""}
      <span class="meta">${openCount} 份待结算</span>`;
    $("#live-banner").innerHTML=data.error?`<div class="callout warn">行情中断。${esc(data.error)}　恢复后只补取缺失行情，错过的预报不补发。</div>`:
      (open&&!following?`<div class="callout">仍在监测 ${data.focus}。切换后将停止该市场的新预报，已签发的等到期再核对。</div>`:"");
    const quote=row?`<strong>${prices(row.price)}</strong><small>USDT　${!live||stale?"上次行情":"最近行情"}　${hms(row.asof/1000)}</small>`:"";
    $("#live-quote").innerHTML=`<div class="row wrap"><b>${a}</b>${quote}</div>
        ${live&&now?`<span class="meta">下一次收盘　${hm(Math.floor(now/300)*300+300)}　·　公开行情约 12 秒刷新一次</span>`:""}`;
    $("#live-quote").hidden=!quote&&!following;
    $("#desk-out").disabled=!data.records.length;
  }
  function strip(s,items,future=false){
    return `<div class="stream-line">${items.map((tuple,j)=>{
      const id=tuple[3];
      const t=s.record.t+(future?j+2:j-11)*300;
      return `<a class="stream-cell ${hues(id)}" href="${link("words",{id})}" ${tip(hm(t)+"　"+W[id].title+"\nI "+tuple[0]+"　P "+tuple[1]+"　D "+tuple[2])}>${glyph(id,31)}<b>${code(id)}</b><small>${captions[id]}</small></a>`;
    }).join("")}</div>`;
  }
  function table(s){
    const {rows}=s,display=$("#live-records");
    if(!rows.length){display.innerHTML="";return;}
    const valid=rows.filter(x=>x.actual&&x.valid);
    const origins=s.whole?valid.filter(x=>x.t%3600===0):valid;
    const brier=k=>mean(origins.map(x=>(x.p[k]-Number(x.actual.cross))**2));
    display.innerHTML=`<div class="card live-log"><div class="cardtop">
       <h2>${s.a} ${s.archive?"存档记录":"本机账本"} <span class="meta">${rows.length} 次起报　·　${valid.length} 次结算</span></h2>
       <div class="row wrap">${segment([["hour","整点计分"],["all","全部计分"]],s.whole?"hour":"all","live-group")}
         <button class="btn small" data-act="live-csv">${ic("download",14)}导出表</button></div></div>
       <div class="log-metrics">${origins.length?
         `<b>Brier　${origins.length} 轮</b>${arms.slice(0,4).map(k=>`<span>${instruments[k]}　<b>${num(brier(k),5)}</b></span>`).join("")}<span class="meta">${s.whole?"相邻整点窗口首尾相接":"每五分钟更新，目标重叠"}</span>`:
         `还没有已结算的${s.whole?"整点":""}预报。早于目标开始的有效记录才计分。`}</div>
       <div class="scroll live-scroll"><table><thead><tr><th>起报</th><th>写盘后报时</th><th>末词</th><th>加词</th><th>去词</th><th>连续</th><th>续写</th><th>实际 / bp</th><th>结算</th></tr></thead>
       <tbody>${rows.map(x=>`<tr class="${s.record?.t===x.t?"active":""}"><td><button data-act="live-record" data-id="${x.t}" class="table-link">${md(x.t)} ${ic("next",13)}</button></td>
        <td>${x.issued?hms(x.issued/1000):"未回执"}</td><td>${word(x.tail,19)}</td><td>${pc(x.p.word)}</td><td>${pc(x.p.base)}</td><td>${pc(x.p.raw)}</td><td>${pc(x.ar)}</td>
        <td>${num(x.actual?.rv,2)}</td><td>${marker(x)}</td></tr>`).join("")}</tbody></table></div>
       <div class="cardfoot"><span>点击起报时点查看当时的行为序列。以下预报均指后一小时越过本市场波动线的概率。</span><button data-act="live-record" class="lnk">回到最新 ${ic("up",14)}</button></div></div>`;
  }
  function marker(x){
    return x.valid?(x.actual?chip(x.actual.cross?"越线":"未越线",x.actual.cross?"warn":"good"):chip(hm(x.t+3900)+" 到期","tint")):chip(x.issued?"过期":"未回执","warn");
  }
  function empty(s){
    const f=s.data.focus===s.a;
    return `<div class="live-invite"><section class="card pad prose">
      <h2>${f?"正在准备第一份预报":"从 "+s.a+" 的下一小时开始"}</h2>
      ${f?loader(esc(s.data.status)):""}
      <p>实时价格只用于显示。模型先读最后一个已收盘时点往前 25 小时的记录，编码成 288 组行为词，与去词、连续和分钟 K 线模型同时计算。</p>
      <p>要检验预测是否有效，把每次输出留在账本。开窗前未拿到报时会单列。结算时比较目标期实际波动和预测概率，保留所有错例。</p>
      <hr><h3>怎么使用</h3>
      <p>点「开始监测」后让本机服务保持运行。浏览器可以关。待预报到期，后台自动核对真实行情。点「停止签发」后仍结算已经写入的预报。</p>
      <p>如需保存，下载预报单、行为文件或全部记录。多次起报共享相邻的行情，整点评分可以避开这部分重叠。</p>
    </section>${preview()}</div>`;
  }
  const scheduleNames={v1_word:"续写 · 加 W",v1_base:"续写 · 去词",direct_word:"小时 · 加 W",direct_base:"小时 · 去词",direct_raw:"小时 · 连续 X"};
  function coverage(x){
    const w=x.watch;if(!w)return "";
    const top=`<div class="between wrap"><h3>滚动一小时　${num(w.past_ratio,3)} 倍警戒线</h3>
      <div class="row wrap">${w.active?chip("起报时已越线","warn"):chip("低波动状态","plain")}<a class="lnk" href="#lab?tab=recovery&view=plan&group=transfer">查看历史时长评估 ${ic("next",14)}</a></div></div>`;
    if(!w.active)return `<section class="live-duty">${top}<p class="meta">上一小时未越线，本轮聚焦越线风险预测；持续时长仅对起报时已越线的市场评估。</p></section>`;
    const t=x.t,answer=x.actual?.watch,span=j=>hm(t+300*(2+j));
    const line=(k,v)=>{
      const err=answer?v.minutes-answer.actual_minutes:null;
      const style=k==="v1_word"?"pl-word":k==="direct_raw"?"pl-cont":"pl-other";
      return `<div class="pl-row ${style}"><span>${scheduleNames[k]}</span>
        ${v.curve.map((p,j)=>`<span class="pl-point ${5*j<v.minutes?"ordered":"free"}" tabindex="0" ${tip(span(j)+" 或之后再越线　"+pc(p,2)+"，原始 "+pc(v.raw[j],2))}>${pc(p,0)}</span>`).join("")}
        <b>${v.minutes}′</b><em>${err===null?"—":Math.max(err,-4*err)}</em></div>`;
    };
    return `<section class="live-duty">${top}
      <p class="meta">${hm(t+300)} 缓冲结束后，过去行情决定持续下限为 ${5*w.lower} 分钟。带词续写预计 ${w.plans.v1_word.minutes} 分钟，至 ${hm(t+300+w.plans.v1_word.minutes*60)}。${answer?"实际持续 "+answer.actual_minutes+" 分钟。":"等待真实行情结算。"}</p>
      <div class="pl-scroll"><div class="pl-matrix">
       <div class="pl-row pl-hours"><span>最后越线概率</span>${Q.range(12).map(j=>`<span>${span(j)}</span>`).join("")}<b>时长</b><em>代价</em></div>
       ${Object.entries(w.plans).map(([k,v])=>line(k,v)).join("")}
       <div class="pl-row pl-actual"><span>实况 / 警戒线</span>${Q.range(12).map(j=>`<span class="${answer?.rolling[j]>1?"exceeded":""}">${answer?num(answer.rolling[j],2):"—"}</span>`).join("")}<b>${answer?answer.actual_minutes+"′":"—"}</b><em></em></div>
      </div></div>
      <p class="meta">每格为本格或以后还有越线的概率。高于 20% 时维持监测。低估一分钟计 4，多计一分钟计 1。使用 2026 年 7 月止开发组拟合的固定校准器。${doc("experiments/recovery/schedule/workstation/README.md","计算方法")}</p>
      </section>`;
  }
  function details(s){
    const x=s.record,{t,u}=x;
    const {seq,branch}=s;
    const title=s.mode==="vol"?"累计波动":"累计对数收益";
    const end=x.actual,step=seq.branches[branch].slice(1);
    const predicted=x.ar*384;
    return `<section class="card live-main">
      <div class="cardtop">
        <div class="row wrap"><h2>${md(t)} 预报</h2>${marker(x)}
         <span class="meta">${s.archive?"历史存档":s.chosen?"查阅历史":"本机最近一轮"}　·　${hm(t+300)} 至 ${hm(t+3900)}</span></div>
        <div class="row wrap">
          <button data-act="live-ticket" class="btn small">${ic("receipt",15)}原始记录</button>
          <button data-act="live-packet" class="btn small">${ic("download",15)}行为文件</button>
        </div>
      </div>
      <div class="stream-columns">
        <div class="stream-stats">
          <div class="meta">实现波动超过 ${bp(x.gate,2)}</div>
          <div class="stream-number"><strong>${pc(x.p.word,2)}</strong>${word(x.tail,27)}</div>
          <div class="live-comps">${arms.slice(1).map(k=>`<div><span>${instruments[k]}</span><b>${pc(x.p[k],2)}</b></div>`).join("")}</div>
          ${Q.blendReadout(x.p)}
          <div class="meta">384 条续写中 ${Math.round(predicted)} 条越线，${pc(x.up)} 收涨。${end?`实际波动 <b>${bp(end.rv,2)}</b>，收益 ${sign(end.net,2)} bp。`:"收盘后叠加实际走势。"}</div>
        </div>
        <div class="stream-chart">
          <div class="between wrap"><h3>${title} <span class="meta">/ bp</span></h3>${segment([["vol","波动"],["price","收益"]],s.mode,"live-mode")}</div>
          <div class="stream-fan" id="live-fan"></div>
          <div class="between wrap"><span class="meta">蓝色带为各时点中间 50% 和 90%　·　实线为中位数${end?"　·　绿色为实际，橙圈为带外":""}</span>
            <button data-act="live-branch" class="btn small">${ic("swap",14)}路径 ${branch+1} / 24</button></div>
        </div>
      </div>
      <div class="inset live-lines">
        ${[["已发生的最后一小时",seq.context.slice(-12),false],["续写的目标小时",step,true],...(end?[["实际的目标小时",seq.actual.seq.slice(1),true]]:[])].map(([title,array,after])=>`<div class="stream-group"><h4>${title}<small>${hm(t+(after?300:-3600))} – ${hm(t+(after?3900:0))}</small></h4>${strip(s,array,after)}</div>`).join("")}
      </div>
      ${Q.liveBands(x.bands,end?.rv)}
      ${coverage(x)}
      <div class="cardfoot"><span>起报时价格 ${prices(x.close)} USDT　·　${x.issued?"写盘后交易所报时 "+hms(x.issued/1000):"未取得交易所报时"}　·　推理 ${num(x.ms)} ms</span>
        <button class="lnk" data-act="live-proof">检视凭据 ${ic("next",14)}</button>
      </div>
    </section>`;
  }
  function graph(s){
    s.stopWatch?.();
    $("#live-display").innerHTML=details(s);
    s.stopWatch=Q.watch($("#live-fan"),el=>Q.drawPaths(el,{
       mode:s.mode,t:s.record.t,u:s.record.u[0],gate:s.record.gate,seq:s.seq,
       truth:s.seq.actual,branch:s.branch,focus:null
    }));
  }
  async function redraw(s){
    if(!s.valid())return;
    s.rows=s.data.records.filter(x=>x.asset===s.a);
    if(!s.archive)pane(s);
    const row=(s.chosen?s.rows.find(x=>x.t===s.chosen):null)||s.rows[0];
    const key=[s.a,s.rows.length,s.rows.filter(x=>x.actual).length,
      row?.hash,row?.valid,row?.actual?.asof,s.chosen,row?null:s.data.status].join("/");
    if(s.signature===key)return;
    if(!row){
      $("#live-display").innerHTML=empty(s);s.record=null;s.signature=key;
      table(s);return;
    }
    const req=++s.request;
    const res=s.archive?s.archive[row.t]:await S.api("record?asset="+s.a+"&t="+row.t);
    if(!s.valid()||s.request!==req||s.a!==row.asset)return;
    if(s.record?.t!==row.t)s.branch=0;
    s.record=row;s.signature=key;s.seq=S.unwrap(res,0);
    if(s.archive)for(const el of $$('[data-act="archived-time"]'))el.setAttribute("aria-pressed",+el.dataset.id===row.t);
    graph(s);table(s);
  }
  async function poll(s){
    if(!s.valid()||s.polling)return;
    s.polling=true;
    try{
      const data=await S.api("live");
      if(!s.valid())return;
      s.data=data;
      await redraw(s);
    }catch(e){
      if(s.valid()){
        $("#live-banner").innerHTML=`<div class="callout warn">未连接到本机服务。当前停在上一条记录。请恢复 python app.py。${esc(e.message)}</div>`;
        $("#reading-clock").innerHTML=chip("连接已断开","warn");
        $("#live-quote").innerHTML="";
      }
    }finally{
      s.polling=false;
      if(s.valid())s.timer=setTimeout(()=>poll(s),s.data?.focus?3200:6800);
    }
  }
  async function follow(a){
    const s=M;await S.api("follow",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({asset:a})});
    if(s.valid()){clearTimeout(s.timer);s.chosen=null;await poll(s);}
  }
  action("live-stop",()=>follow(null));
  action("live-go",()=>follow(M.a));
  action("live-group",x=>{M.whole=x==="hour";table(M);});
  action("live-mode",x=>{M.mode=x;graph(M);});
  action("live-branch",()=>{M.branch=(M.branch+1)%24;graph(M);});
  action("live-record",async t=>{const s=M;s.chosen=t?+t:null;await redraw(s);if(s.valid())$("#live-display").scrollIntoView({block:"start"});});
  action("live-csv",()=>{
    const rows=M.rows;
    S.csv("QuantLLM-"+M.a+".csv",[["asset","t_utc","issued_utc_ms","valid","gate_bp",...arms,"sample_p","sample_up","settled_utc_ms","rv_bp","net_bp","past_gate_ratio","already_high","v1_word_min","v1_base_min","direct_word_min","direct_raw_min","actual_min","sha256"],
       ...rows.map(r=>[r.asset,stamp(r.t,0),r.issued,r.valid,r.gate,...arms.map(k=>r.p[k]),r.ar,r.up,r.actual?.asof,r.actual?.rv,r.actual?.net,r.watch?.past_ratio,r.watch?.active,r.watch?.plans?.v1_word?.minutes,r.watch?.plans?.v1_base?.minutes,r.watch?.plans?.direct_word?.minutes,r.watch?.plans?.direct_raw?.minutes,r.watch?.active?r.actual?.watch?.actual_minutes:null,r.hash])]);
  });
  action("live-packet",()=>{
    const {record:v,seq}=M;
    QPacket.download(QPacket.pack({asset:v.asset,t:v.t,u:v.u,tokens:seq.context}),v.asset+"-"+v.t+".qlm");
  });
  action("live-json",()=>S.download("QuantLLM-summary.json",JSON.stringify(M.data.records,null,2),"application/json"));
  action("live-ticket",async()=>{
    const v=M.record,item=M.archive?M.archive[v.t]:await S.api("record?asset="+v.asset+"&t="+v.t+"&raw=1");
    S.download(v.asset+"-"+v.t+".json",JSON.stringify(item),"application/json");
  });
  action("live-proof",()=>{
    const v=M.record;
    popup("本机凭据",`<div class="prose">
       <p>${v.asset} / USDT　·　${stamp(v.t)} 北京时间起报</p>
       <p>预报保存后取得交易所时间 ${v.issued?stamp(v.issued/1000):"失败"}，目标于 ${stamp(v.t+300)} 开始。${v.valid?"预报提前 "+num(v.t+300-v.issued/1000,2)+" 秒。":"本轮记录留档，不纳入准点评分。"}</p>
       <p>SHA-256 摘要与原始报文一一对应，配合交易所报时可完整核验签发先后与内容完整性。</p>
       ${[["闭合行情",v.data],["行为文件",v.packet],["预测",v.hash],["真实结果",v.actual?.hash]].map(([k,x])=>`<h3>${k}</h3><pre>${x||"未结算"}</pre>`).join("")}
       <p>${doc("docs/本机工作台.md","复算方式和存档位置")}</p></div>`);
  });
  async function review(host,valid,symbol){
    const btc=symbol==="BTC";
    const archive=await S.file(btc?"btc-band-ticket":"receipts");
    if(!valid())return;
    const records=Object.values(archive).map(({info,answer})=>({...info,actual:answer})).sort((a,b)=>b.t-a.t);
    const s=M={host,valid,a:symbol,data:{records},archive,record:null,chosen:records.at(-1).t,mode:"vol",branch:0,request:0,whole:false};
    Q.unmount=()=>s.stopWatch?.();
    host.innerHTML=`<div class="page-head"><div><h1>${symbol} / USDT　工作台存档</h1><p>${btc?"目标开始前 66.34 秒写下。原区间和校准区间同时签发，结算时再叠加真实行情。":"三次预报均于目标开始前在这台电脑生成。目标时段互相重叠，结局在网络恢复后取回。"}</p></div>
     <div class="row wrap"><a class="btn" href="#live">${ic("prev",15)}返回实时服务</a>${doc("docs/本机工作台.md","本机复算")}</div></div>
     <div class="between wrap" style="margin-bottom:15px"><div class="row wrap">${chip((btc?"2027.01.01":"2026.12.31")+" · 北京时间")}${segment(records.slice().reverse().map(r=>[r.t,hm(r.t)]),s.chosen,"archived-time")}</div><div class="row wrap"><a class="lnk" href="#live?archived=${btc?"ASTR":"BTC"}">切换到 ${btc?"ASTR":"BTC"} ${ic("next",14)}</a><a class="lnk" download href="${btc?"samples/bands/issued.json":"samples/receipts/ASTR-issued.json"}">未结算原件 ${ic("download",14)}</a>${btc?'<a class="lnk" download href="samples/bands/closed.json">结算件 ↓</a>':""}</div></div>
     <div id="live-display"></div><div id="live-records"></div>`;
    await redraw(s);
  }
  action("archived-time",id=>Q.actions["live-record"](id));
  function watchFocus(s,t){
    const data=s.archive[t], row=s.rows.find(x=>x.t===t);
    if(!data||!row)return;
    s.record=row;s.a=row.asset;s.seq=S.unwrap(data,0);s.branch=0;
    history.replaceState(null,"",link("live",{archived:"watch",t}));
    graph(s);
    $("#watch-origin").textContent=row.asset+" / USDT";
    $("#watch-issued").href="samples/watch/"+t+"-issued.json";
    for(const el of $$("[data-act=watch-choose]"))el.closest("tr").classList.toggle("active",+el.dataset.id===t);
  }
  action("watch-choose",time=>{watchFocus(M,+time);$("#watch-origin").scrollIntoView({block:"center"});});
  async function watchReview(host,valid,opt){
    const archive=await S.file("watch");
    if(!valid())return;
    const rows=Object.values(archive).map(({info,answer})=>({...info,actual:answer})).sort((a,b)=>a.t-b.t);
    const s=M={host,valid,rows,archive,mode:"vol",branch:0};
    if(!rows.length){host.innerHTML=`<p>这一轮没有收到新预报。${doc("samples/watch/约定.md","原始安排")}</p>`;return;}
    Q.unmount=()=>s.stopWatch?.();
    const calls=rows.filter(x=>x.valid), alarms=calls.filter(x=>x.watch.active), closed=calls.filter(x=>x.actual);
    const list=rows.map(r=>{
      const y=r.actual,w=r.watch,n=w.plans.v1_word?.minutes;
      return `<tr><td><button class="table-link" data-act="watch-choose" data-id="${r.t}">${hm(r.t)} ${ic("next",14)}<b>${esc(r.asset)}</b></button></td>
         <td>${r.issued?hms(r.issued/1000):"未回执"}</td><td>${num(w.past_ratio,3)} ×</td><td>${word(r.tail,19)}</td>
         <td>${pc(r.p.word,2)}</td><td>${pc(r.p.base,2)}</td>
         <td>${w.active?n+" 分钟":'<span class="pl-muted">未触发</span>'}</td>
         <td>${w.active&&y?.watch?y.watch.actual_minutes+" 分钟":"—"}</td>
         <td>${y?num(y.rv/r.gate,3)+" ×":"—"}</td><td>${marker(r)}</td></tr>`;
    }).join("");
    host.innerHTML=`<div class="page-head"><div><h1>新年持续时长记录　<span class="meta">2027 年 1 月 1 日，北京时间</span></h1>
       <p>每次选择过去一小时波动与本市场警戒线比值最高的交易对。预报写入后即向交易所获取报时，目标窗口滚动重叠 55 分钟。</p></div>
       <div class="row wrap"><a class="btn" href="#live">${ic("prev",15)}回到实时服务</a>${doc("samples/watch/约定.md","选取规则")}</div></div>
     <div class="stack">
      <section class="card pl-ledger"><div class="cardtop between wrap"><h2>${calls.length} / 13 轮及时　·　${closed.length} 轮结算　·　${alarms.length} 轮触发持续评估</h2>
        <button class="btn small" data-act="live-csv">${ic("download",14)}导出预报</button></div>
        <div class="scroll"><table><thead><tr><th>时间与市场</th><th>报时</th><th>此前 / 线</th><th>末词</th><th>带词</th><th>去词</th><th>预计</th><th>实测</th><th>结算 / 线</th><th>结果</th></tr></thead><tbody>${list}</tbody></table></div>
        <div class="source">起报时已越线的市场进入持续时长评估。${alarms.length?"表内预计时长取带词语言模型的校准后续写。":"该时段未触发高波动持续评估。"}点击左侧市场查看每次的输入、预测和真实行情。${doc("samples/watch/summary.json","逐条存档")}</div>
      </section>
      <div class="between wrap"><h2 id="watch-origin"></h2><a id="watch-issued" download class="lnk">结算前的原件 ${ic("download",14)}</a></div>
      <div id="live-display"></div>
      <div class="cardfoot">退警校准系数固定到 2026 年 7 月止。相邻轮次窗口重叠 55 分钟，按单轮独立解读。<a class="lnk" href="#lab?tab=recovery&view=plan&group=transfer">在整年行情中评估持续时长 ${ic("next",14)}</a></div>
     </div>`;
     watchFocus(s,rows.find(x=>x.t===+opt.t)?.t??(alarms[0]||calls[0]||rows[0]).t);
  }
  Q.views.live=async(opt,host,valid)=>{
    if(opt.archived==="bands")return Q.bandStudy(opt,host,valid);
    if(opt.archived==="watch")return watchReview(host,valid,opt);
    if(["ASTR","BTC"].includes(opt.archived))return review(host,valid,opt.archived);
    if(location.protocol==="file:"){host.innerHTML=offline();return;}
    let data;
    try{data=await S.api("live");if(!data.markets)throw Error("未找到行情接口。");}
    catch(e){if(valid())host.innerHTML=offline(e.message);return;}
    if(!valid())return;
    const s=M={host,valid,a:D.assets.includes(opt.a)?opt.a:(data.focus||data.records[0]?.asset||"ATOM"),
       data,record:null,chosen:null,mode:"vol",branch:0,request:0,whole:true};
    Q.unmount=()=>{clearTimeout(s.timer);s.stopWatch?.();};
    shell(s);await redraw(s);if(valid())s.timer=setTimeout(()=>poll(s),2000);
  };
})();
