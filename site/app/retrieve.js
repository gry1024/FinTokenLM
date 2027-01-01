/* Historical retrieval. The monthly QLM archives alone produce the shortlist.
   Only an explicit verification request opens the independent fact rows. */
(()=>{
  "use strict";
  const {S,W,$,ic,pc,num,sign,md,stamp,hm,chip,link,tip,help,segment,doc,loader,
    glyph,hues,code,captions,word,action,notify,popup,range}=Q;
  const tasks={AB:["成交额","集中","分散"],BA:["成交额","分散","集中"],
    CD:["成交笔数","集中","分散"],DC:["成交笔数","分散","集中"],
    EF:["主动成交","偏买","偏卖"],FE:["主动成交","偏卖","偏买"]};
  const marks={A:"至少 60% 的成交额挤在一格",B:"单格成交额最多占 25%，至少 12 格有成交",
    C:"至少 60% 的成交笔数挤在一格",D:"单格笔数最多占 25%，至少 12 格有成交",
    E:"主动净买额占比至少 50%",F:"主动净卖额占比至少 50%"};
  const modelNames={W:"加行为词",IPD:"去词"};
  const labels={extra:"加词找回",miss:"加词误报",lost:"加词漏掉",reverse:"顺序相反"};
  const limits=[1,3,5,10,20,30],gaps=range(11).map(k=>5*(k+1)),perPage=7;
  const key=h=>h.asset+"-"+h.t;
  const when=(h,k)=>hm(h.t+(k+1)*300);
  const flip=m=>m==="W"?"IPD":"W";
  const face=q=>tasks[q][0]+" "+tasks[q].slice(1).join(" → ");
  const found=h=>h.matches?.some(([i,j])=>i===h.guess[0]&&j===h.guess[1]);
  const focusPair=h=>found(h)?h.guess:h.matches?.[0]||h.guess;
  const standard=s=>s.minutes===30&&s.take===10&&!s.market;
  let active,pending;
  async function library(){
    if(!pending)pending=Promise.all([S.file("look"),S.file("streams")]).then(async([look,streams])=>{
      const lib=await QIndex.open(streams,look.readers);
      return {...look,lib,start:streams.start,end:streams.end};
    }).catch(e=>{pending=null;throw e;});
    return pending;
  }
  function reason(h){
    if(!h.facts)return "未核对";
    if(h.correct)return found(h)?"两段都对":"小时命中";
    if(h.opposite)return "仅反向成立";
    if(!h.facts.some(v=>v[0])&&!h.facts.some(v=>v[1]))return "都未出现";
    if(!h.facts.some(v=>v[0]))return "缺少"+tasks[h.pair][1];
    if(!h.facts.some(v=>v[1]))return "缺少"+tasks[h.pair][2];
    return "间隔过长";
  }
  function matchingHours(s,audit){
    // Count the full denominator, including hours outside both shortlists.
    let total=0,available=0;
    const a="ABCDEF".indexOf(s.q[0]),div=3**Math.floor(a/2),side=1+(a%2);
    for(let m=0;m<audit.assets.length;m++){
      if(s.market&&s.market!==audit.assets[m])continue;
      let n=0;
      for(let h=0;h<audit.hours;h++){
        let prev=-20;
        const off=(m*audit.hours+h)*12;
        for(let j=0;j<12;j++){
          const value=Math.floor(audit.cells[off+j]/div)%3;
          if(value===side)prev=j;
          if(value===3-side&&(j-prev)*5<=s.minutes){n++;break;}
        }
      }
      total+=n;available+=Math.min(s.take,n);
    }
    return {total,available};
  }
  function tally(s){
    const keep={};
    for(const m of ["W","IPD"]){
      const a=s.rows[m],b=s.map[flip(m)];
      keep[m]={hits:a.filter(r=>r.correct).length,pin:a.filter(found).length,
        wrong:a.filter(h=>!h.correct&&h.opposite).length,
        newHits:a.filter(h=>!b.has(key(h))&&h.correct).length,
        switches:a.filter(h=>!b.has(key(h))).length};
    }
    return keep;
  }
  function index(s){
    s.map={};
    for(const m of ["W","IPD"])s.map[m]=new Map(s.rows[m].map(r=>[key(r),r]));
  }
  function lookup(s){
    s.rev++;s.checked=false;s.busy=false;s.filter="all";s.rows={};s.ranks={};
    for(const model of ["W","IPD"]){
      const list=QIndex.search(s.lib,s.q,{model,take:limits.at(-1),minutes:s.minutes,asset:s.market});
      s.ranks[model]=new Map(list.map(h=>[key(h),h.rank]));
      s.rows[model]=list.filter(h=>h.rank<=s.take).sort((a,b)=>a.rank-b.rank||a.t-b.t||a.asset.localeCompare(b.asset));
    }
    index(s);
  }
  function visible(s){
    const list=s.rows[s.model];
    return list.filter(h=>s.filter==="all"||(s.filter==="right"&&h.correct)||
      (s.filter==="wrong"&&!h.correct)||(s.filter==="swap"&&!s.map[flip(s.model)].has(key(h))));
  }
  function select(s,wanted){
    s.list=visible(s);
    let n=s.list.findIndex(h=>key(h)===wanted);
    if(n<0)n=0;
    s.h=s.list[n];s.page=Math.floor(n/perPage);s.k=s.h?focusPair(s.h)[0]:0;
  }
  function remember(s){
    history.replaceState(null,"",link("retrieve",{q:s.q,max:s.minutes,take:s.take,model:s.model,
      market:s.market||null,a:s.h?.asset,t:s.h?.t}));
  }
  function field(title,id,items,current){
    return `<label><span>${title}</span><select id="rt-${id}" aria-label="${title}">${items.map(([v,l])=>
      `<option value="${v}"${current==v?" selected":""}>${l}</option>`).join("")}</select></label>`;
  }
  function intro(s){
    const count=s.rows[s.model].length;
    return `<header class="page-head"><div><h1>情境检索</h1>
      <p>仅基于行为词月档检索高相关历史小时，再调取独立成交记录逐格核验。</p></div>
      <div class="row wrap"><button class="btn" data-act="rt-guide">${ic("info")} 检索方法</button>
        <button class="btn" data-act="rt-csv">${ic("download")} 导出${s.checked?"核验结果":"查档单"}</button></div></header>
      <section class="card rt-controls">
        <div class="rt-form">
          <div class="rt-query">
          ${field("先后出现的情境","q",Object.keys(tasks).map(k=>[k,face(k)]),s.q)}
          <button class="btn icon" data-act="rt-swap" aria-label="交换先后顺序"${tip("交换先后顺序") }>${ic("swap",17)}</button></div>
          ${field("最多间隔","max",gaps.map(k=>[k,k+" 分钟"]),s.minutes)}
          ${field("市场","market",[["","全部 16 个"],...s.overview.assets.map(k=>[k,k])],s.market)}
          ${field("每个市场","take",limits.map(k=>[k,"前 "+k+" 段"]),s.take)}
          <div class="rt-mode">${segment([["W","加行为词"],["IPD","去词"]],s.model,"rt-model","读哪些分量")}</div>
          <button class="btn ${s.checked?"tint":"primary"}" data-act="rt-check" ${s.busy?"disabled":""}>
            ${ic(s.checked?"hide":"checknote")}${s.busy?"核对中…":s.checked?"收起核验":"核对 "+count+" 段"}</button>
        </div>
        <div class="rt-rule"><span><i>先</i>${marks[s.q[0]]}</span><span><i>后</i>${marks[s.q[1]]}</span>
        <span>五分钟分 20 格，每格 15 秒 ${help("两段都要达到本市场的历史五分钟"+("CD".includes(s.q[0])?"笔数":"成交额")+"单位。只找同一小时内的组合。")}</span></div>
      </section>`;
  }
  function stats(s){
    if(!s.checked)return "";
    const {total,available}=s.full,m=s.tally[s.model],other=s.tally[flip(s.model)],n=s.rows[s.model].length;
    const metrics=[["查对的小时",m.hits+"<small> / "+n+"</small>","查准率 "+pc(m.hits/n,2)],
      ["误报",n-m.hits,"其中 "+m.wrong+" 段只符合倒序"],
      ["两处时间都找准",m.pin,"每小时只核对高亮的两块"],
      ["与"+modelNames[flip(s.model)]+"的 "+other.hits+" 个相比",sign(m.hits-other.hits,0),
        "新找到 "+m.newHits+"，漏掉 "+other.newHits]];
    const otherRows=s.overview.main.filter(z=>z.query===s.q);
    return `<section class="card rt-summary" aria-live="polite">
       <div class="rt-metrics">${metrics.map(([k,v,p])=>`<div><span>${k}</span><strong>${v}</strong><small>${p}</small></div>`).join("")}</div>
       <div class="cardfoot"><span>全月共 ${num(total)} 个符合条件的小时，召回 ${total?pc(m.hits/total,2):"—"}。按当前名额最多能找到 ${available} 个。</span>
       ${standard(s)?`<button class="lnk" data-act="rt-baselines">同样多给 5 位，形态码找到 ${otherRows.find(x=>x.arm==="shape").hits} 个 ${ic("next",13)}</button>`:""}
       </div></section>`;
  }
  function trialButtons(s){
    if(s.q!=="AB"||s.market||s.minutes!==30||s.take<3)return "";
    const icons=s.examples.filter(x=>s.map[x.tag==="lost"?"IPD":"W"].has(key(x)));
    return `<div class="rt-presets"><span>回看样例</span>${icons.map(x=>`<button class="btn small" data-act="rt-example" data-id="${x.tag}" aria-pressed="${s.h&&key(x)===key(s.h)}">${x.asset}${s.checked&&s.take===10?" · "+labels[x.tag]:""}</button>`).join("")}
       ${help("默认设置下核对全月后展示各类型代表性案例以解析机制；INJ 切换至去词版视图。")}</div>`;
  }
  function shortlist(s){
    const start=s.page*perPage,end=Math.min(start+perPage,s.list.length);
    return `<aside class="card rt-queue">
      <div class="rt-top"><h2>查档单 <span class="meta">${s.rows[s.model].length} 段</span></h2>
      ${field("筛选","filter",[["all","全部"],["swap","只在本组"],...(s.checked?[["right","命中"],["wrong","误报"]]:[])],s.filter)}</div>
      <div class="rt-listhead"><span>市场内排名</span><span>起始时间</span><span>${s.checked?"核验":"分数"}</span></div>
      ${s.list.slice(start,end).map((h,i)=>`<button class="rt-choice" data-act="rt-choose" data-id="${start+i}" aria-pressed="${s.h===h}">
        <span><small>${h.rank}</small>${h.asset}</span><time>${md(h.t)}</time>
        ${s.checked?chip(h.correct?"命中":"误报",h.correct?"good":"warn"):`<span>${num(h.score,3)}</span>`}</button>`).join("")||
        '<div class="empty">当前筛选下没有记录</div>'}
      <div class="cardfoot"><span>${end?start+1:0}–${end} / ${s.list.length}</span>
       <div class="row">${[-1,1].map(v=>`<button class="btn icon small" data-act="rt-page" data-id="${v}" aria-label="${v<0?"上一页":"下一页"}" ${(v<0?!s.page:end>=s.list.length)?"disabled":""}>${ic(v<0?"prev":"next")}</button>`).join("")}</div>
      </div></aside>`;
  }
  function trace(s){
    const h=s.h;
    return `<div class="rt-grid">${h.ids.map((ids,j)=>{
      const w=ids[3],g=h.guess.indexOf(j),f=h.facts?.[j]?.findIndex(Boolean);
      return `<button class="rt-step" data-act="rt-step" data-id="${j}" aria-pressed="${s.k===j}"
         aria-label="${when(h,j)} ${s.model==="W"?code(w):"去词"}"
         ${tip(when(h,j)+" 截止 · I"+ids[0]+" P"+ids[1]+" D"+ids[2]+(s.model==="W"?" · "+code(w)+" "+W[w].title:""))}>
       <time>${when(h,j)}</time>
       ${s.model==="W"?`<span class="rt-tile ${hues(w)}">${glyph(w,24)}<b>${code(w)}</b></span>`:
         `<span class="rt-tile slate"><b>I${ids[0]}</b><small>P${ids[1]} D${ids[2]}</small></span>`}
       <span class="rt-signal">${h.ab[j].map((p,k)=>`<i style="height:${Math.max(1,Math.round(p*100))}%"></i>`).join("")}</span>
       <span class="rt-mark ${g>=0?"is-guess":""}">${g===0?"先":g===1?"后":"·"}</span>
       ${s.checked?`<span class="rt-mark ${f>=0?"is-real":""}">${f===0?"先":f===1?"后":"·"}</span>`:""}
       </button>`;
    }).join("")}</div>`;
  }
  function pairLink(h,pair){
    return pair.map(k=>`<button data-act="rt-step" data-id="${k}">${when(h,k)}</button>`).join(ic("arrow",14));
  }
  function follow(s){
    if(!s.h||s.model==="IPD")return `<a class="lnk" href="#words?tab=search">改按词号查 ${ic("arrow",14)}</a>`;
    const h=s.h,[i,j]=focusPair(h),a=h.ids[i][3],b=h.ids[j][3];
    const q=[a,...Array(j-i-1).fill(-1),b].join(".");
    const hint=(h.correct?"按实际匹配的两处":"按模型标出的两处")+"取词号和时间间隔，中间词不限。改查词典中的后续行情，原成交条件不再适用。";
    return `<a class="lnk" href="${link("words",{tab:"search",q})}"${tip(hint)}>查 ${code(a)} 到 ${code(b)} 相隔 ${(j-i)*5} 分钟的后续行情 ${ic("arrow",14)}</a>`;
  }
  function checkText(h){
    if(h.correct)return `${pairLink(h,focusPair(h))}<span>${found(h)?"两块都对":h.matches.length>1?"共 "+h.matches.length+" 对，标记有偏差":"标记有偏差"}</span>`;
    if(h.opposite){
      for(let k=0;k<11;k++)if(h.facts[k][1]){
        const b=h.facts.findIndex((f,j)=>j>k&&(j-k)*5<=h.minutes&&f[0]);
        if(b>=0)return `${pairLink(h,[k,b])}<span>顺序相反</span>`;
      }
    }
    return `<span>${reason(h)}</span>`;
  }
  function bars(x,k,h){
    const q=x.raw.slice(k*20,k*20+20);
    const n=q.reduce((v,a)=>v+a[0],0),value=q.reduce((v,a)=>v+a[1],0),
          count=q.filter(a=>a[0]).length,net=q.reduce((v,a)=>v+a[2],0);
    const byN="CD".includes(h.pair[0]),bySide="EF".includes(h.pair[0]),title=tasks[h.pair][0];
    const data=q.map(r=>r[byN?0:1]),high=Math.max(...data),total=byN?n:value;
    const peak=bySide?(net>0?"净买":net<0?"净卖":"净额"):"最大一格";
    const unit=x.units[byN?2:1];
    return `<div class="rt-cells"><div class="between wrap"><b>${hm(h.t+k*300)} – ${when(h,k)}　${title}分布</b>
      <span>${peak} <strong>${total?pc((bySide?Math.abs(net):high)/total,2):"—"}</strong> · ${count} 格有成交</span></div>
      <div class="rt-bars" aria-label="每十五秒的${title}">${q.map(([n,v,f],i)=>{
        const label=n+" 笔 · "+num(v,2)+" USDT · 净主动买 "+sign(f,2);
        return `<button data-act="rt-cell" data-id="${i}"
        aria-label="${i+1} 格 ${label}"${tip(stamp(h.t+k*300+i*15).slice(11)+" 起 · "+label)}>
         <i class="${bySide?(f<0?"sell":"peak"):data[i]===high?"peak":""}" style="height:${data[i]?Math.max(2,100*data[i]/high):0}%"></i></button>`;
      }).join("")}</div>
      <div class="between"><span>0 秒</span><span>每格 15 秒</span><span>5 分钟</span></div>
      <div class="rt-factline">${num(n)} 笔 · ${num(value,2)} USDT · ${byN?"笔数":"成交额"}为历史单位的 ${num(total/unit,2)} 倍${bySide?" · 柱高按成交额，蓝色净买，橙色净卖":""}</div></div>`;
  }
  function detail(s){
    const h=s.h;
    if(!h)return '<section class="card empty">请切换查档单筛选条件</section>';
    const k=s.k,id=h.ids[k],w=id[3],f=h.facts?.[k],ref=s.ranks[flip(s.model)].get(key(h));
    const x=s.checked&&s.examples.find(a=>key(a)===key(h));
    const end=h.t+3600,available=end>=s.start&&end<=s.end;
    const ab=tasks[h.pair].slice(1);
    return `<section class="card rt-hour">
      <div class="rt-top"><div>
        <div class="row wrap"><h2>${h.asset} / USDT</h2><strong>${md(h.t)} – ${hm(end)}</strong>
         ${s.checked?chip(h.correct?"命中":"误报",h.correct?"good":"warn"):chip("未核验")}</div>
         <div class="meta">${modelNames[s.model]}第 ${h.rank} 名 · ${modelNames[flip(s.model)]}${ref?"第 "+ref+" 名"+(ref>s.take?"，未入选":""):"未入前 "+s.take}
         ${help("同一品种内排名。两个版本独立标定，检索分数用于同品种内候选优先级排序，概率校准评估见预测服务页。")}</div></div>
         <div class="row">${[-1,1].map(d=>`<button class="btn icon small" data-act="rt-go" data-id="${d}" aria-label="${d<0?"上一段":"下一段"}" ${s.list[s.list.indexOf(h)+d]?"":"disabled"}>${ic(d<0?"prev":"next")}</button>`).join("")}</div>
      </div>
      <div class="rt-lanes"><span><i></i>${ab[0]}分数</span><span><i></i>${ab[1]}分数</span>
        <span>按五分钟结束时间排列</span></div>
      ${trace(s)}
      <div class="rt-clock"><span class="rt-guess">模型标出　${pairLink(h,h.guess)}</span>
        ${s.checked?`<span class="${h.correct?"rt-yes":"rt-no"}">实际　${checkText(h)}</span>`:
          '<span class="meta">核对后可见实际时间</span>'}</div>
      <div class="rt-inspect">
        <div class="between wrap"><div class="row wrap"><b>${when(h,k)}</b>${s.model==="W"?`<a href="${link("words",{id:w})}" class="lnk">${word(w,18)} ${captions[w]} ${ic("next",12)}</a>`:""}
        <span class="meta">I${id[0]}　P${id[1]}　D${id[2]}</span></div>
        <div class="row wrap">${ab.map((name,j)=>`<span class="rt-value">${name} ${num(h.ab[k][j],3)}</span>`).join("")}
          ${f?chip(f[0]?"实为"+ab[0]:f[1]?"实为"+ab[1]:"均不符合",f[0]||f[1]?"good":""):""}</div></div>
        ${x?bars(x,k,h):s.checked?'<p>这段只附逐块条件记录。默认检索的四个样例另有 15 秒明细。</p>':'<p>点击任意时间块查看分数。模型标出的是两项分数乘积最大的一对，整小时内任意一对满足就算命中。</p>'}
      </div>
      <div class="cardfoot"><a class="lnk" href="samples/december/${h.asset}.qlm.gz" download>${ic("download",14)} ${h.asset} 行为月档</a>
      ${x?'<button class="lnk" data-act="rt-raw">导出 240 格原始统计</button>':""}
      ${available?`<a class="lnk" href="${link("codec",{a:h.asset,t:end,type:"month"})}">从这一小时末续写 ${ic("arrow",14)}</a>`:""}</div>
      </section>`;
  }
  function render(s){
    remember(s);
    s.host.innerHTML=`<div class="rt-page">${intro(s)}
      <div class="rt-context"><span>${num((s.market?1:16)*s.overview.hours)} 个小时 · 2026 年 12 月 1–30 日 UTC 月档 · 界面北京时间</span>
       ${trialButtons(s)}</div>${stats(s)}
       <div class="rt-panels"><div id="rt-focus">${detail(s)}</div><div id="rt-order">${shortlist(s)}</div></div>
       <div class="rt-bottom"><span>在同一自然小时内检索时序行为模式，展示已发生历史形态的相似性检索与核验结果。</span>
       <div class="row wrap">${doc("experiments/indexer/README.md","检索研究")}${follow(s)}</div></div></div>`;
    for(const [id,name] of [["q","q"],["max","minutes"],["market","market"],["take","take"]]){
      $("#rt-"+id).onchange=e=>{
        s[name]=(id==="take"||id==="max")?+e.target.value:e.target.value;
        lookup(s);select(s);render(s);
      };
    }
    $("#rt-filter").onchange=e=>{s.filter=e.target.value;select(s,s.h&&key(s.h));render(s);};
  }
  function fromGrid(i){
    const s=active,h=s.h=s.list[i];
    s.page=Math.floor(i/perPage);s.k=focusPair(h)[0];render(s);
    if(window.innerWidth<=850)$("#rt-focus").scrollIntoView({block:"start"});
  }
  action("rt-swap",()=>{const s=active;s.q=s.q[1]+s.q[0];lookup(s);select(s);render(s);});
  action("rt-model",model=>{
    const s=active;
    if(s.h&&!s.map[model].has(key(s.h)))notify(s.h.asset+" 这一小时未入选，已改看当前列表第一段");
    s.model=model;s.filter="all";
    select(s,s.h&&key(s.h));render(s);
  });
  action("rt-check",async()=>{
    const s=active,rev=s.rev;
    if(s.checked){const k=s.h&&key(s.h);lookup(s);select(s,k);render(s);return;}
    if(s.busy)return;
    s.busy=true;render(s);
    try{
      const audit=await S.file("proof");
      if(!s.valid()||s.rev!==rev)return;
      const keep=s.h&&key(s.h);
      for(const m of ["W","IPD"])s.rows[m]=QIndex.verify(s.rows[m],audit);
      index(s);
      s.full=matchingHours(s,audit);s.tally=tally(s);s.checked=true;select(s,keep);
    }finally{
      if(s.valid()&&s.rev===rev){
        s.busy=false;render(s);
        if(s.checked&&window.innerWidth<=620)$(".rt-summary").scrollIntoView({block:"start"});
      }
    }
  });
  action("rt-example",id=>{
    const s=active,h=s.examples.find(x=>x.tag===id);
    s.model=id==="lost"?"IPD":"W";s.filter="all";select(s,key(h));render(s);
    if(window.innerWidth<=850)$("#rt-focus").scrollIntoView({block:"start"});
  });
  action("rt-step",k=>{
    const s=active;s.k=+k;$("#rt-focus").innerHTML=detail(s);
    $('#rt-focus .rt-step[aria-pressed="true"]').focus({preventScroll:true});
  });
  action("rt-cell",id=>{
    const s=active,h=s.h,x=s.examples.find(x=>key(x)===key(h)),i=+id;
    const [n,q,f]=x.raw[s.k*20+i];
    notify(`${stamp(h.t+s.k*300+i*15).slice(11)} 起　${n} 笔 · ${num(q,2)} USDT · 净买 ${sign(f,2)}`);
  });
  action("rt-page",d=>{const s=active;s.page+=+d;render(s);});
  action("rt-go",d=>fromGrid(active.list.indexOf(active.h)+Number(d)));
  action("rt-choose",i=>fromGrid(+i));
  action("rt-csv",()=>{
    const s=active,rows=s.rows[s.model],other=s.map[flip(s.model)];
    const head=["market","origin_utc","hour_utc_seconds","query","max_minutes","budget","model","rank","score",
      "other_model_rank_in_budget","guess_end_min1","guess_end_min2","ipd_only_or_word","book"];
    if(s.checked)head.push("correct","both_endpoints","why","matching_minutes","opposite");
    const records=rows.map(h=>{
      const row=[h.asset,stamp(h.t,0),h.t,h.pair,h.minutes,s.take,s.model,h.rank,h.score,other.get(key(h))?.rank,
        ...h.guess.map(i=>5*(i+1)),h.ids.map(z=>s.model==="W"?code(z[3]):z.slice(0,3).join(".")).join(" "),s.overview.book];
      if(s.checked)row.push(+h.correct,+found(h),reason(h),h.matches.map(a=>a.map(k=>(k+1)*5).join("-")).join(" "),+h.opposite);
      return row;
    });
    S.csv(`检索-${s.q}-${s.minutes}分-${s.model}-${s.take}-${s.checked?"已核验":"查档单"}.csv`,[head,...records]);
  });
  action("rt-raw",()=>{
    const s=active,h=s.h,x=s.examples.find(a=>key(a)===key(h));
    S.csv(`${h.asset}-${h.t}-15秒.csv`,[["market","start_utc","start_seconds","n","quote_usdt","net_buy_usdt","unit_quote","unit_count"],
      ...x.raw.map((r,i)=>[h.asset,stamp(h.t+15*i,0),h.t+15*i,...r,x.units[1],x.units[2]])]);
  });
  action("rt-baselines",()=>{
    const s=active,list=s.overview.main.filter(x=>x.query===s.q);
    const aliases={W:"加行为词",IPD:"去词",Wonly:"仅 W 和笔数尺度",manual:"分钟线手工码",shape:"历史形态码"};
    popup(face(s.q)+" · 同预算对照",`<div class="prose"><p>每个市场检索前十段高分候选。即使某个品种的真例少于十个，近似检索仍提交十段。所有结果用同一批真实成交核对。</p>
      <div class="scroll"><table><thead><tr><th>排序依据</th><th>命中</th><th>误报</th><th>查准率</th><th>召回率</th></tr></thead>
      <tbody>${list.map(r=>`<tr class="${r.arm===s.model?"active":""}"><td>${aliases[r.arm]}</td><td>${r.hits}</td><td>${r.false}</td><td>${pc(r.precision,2)}</td><td>${pc(r.recall,2)}</td></tr>`).join("")}</tbody></table></div>
      <p>随机抽取 160 段，平均能找到 ${num(list[0].random,1)} 段。手工码使用事先选定的分钟线条件，直接保留了主动买卖方向。形态码按相似历史聚类。</p>
      <p>如果只为这六个问题建索引，三组条件各有三种状态，一共 27 种，同样 5 位就能精确存下。按本次名额能找出 ${s.full.available} 段。近似排序的优势在于零额外存储开销，直接复用既有行为词月档即可支持临时多维时序查询。</p>
      ${doc("experiments/indexer/README.md","成本和查询结果")}</div>`,{class:"large"});
  });
  action("rt-guide",()=>{
    const s=active;
    popup("怎样独立核对检索结果",`<div class="prose">
      <h3>只读词，先交出查档单</h3>
      <p>每小时有 12 个五分钟块。模型用 10–11 月另外 16 个市场学会为每块估计六个条件。一个版本看强度、节奏、方向和 W，另一个去掉 W，两个版本都知道历史笔数单位。检索时仅使用行为月档和标定表。</p>
      <p>分数越高，越优先在这个市场内检查。若位置合适的组合有多种，整小时分数会累计这些机会。高亮的一对只按两端分数乘积选择。相邻词共用历史，分数不等于实际命中率。</p>
      <h3>再翻出独立的成交记录</h3>
      <p>同一小时内，先出现“${marks[s.q[0]]}”，${s.minutes===5?"5":"5–"+s.minutes} 分钟后出现“${marks[s.q[1]]}”。每块还要达到历史五分钟${"CD".includes(s.q[0])?"笔数":"成交额"}单位。每小时只算一次，允许两个方向都出现。每条时间标的是五分钟块结束时刻。</p>
      <p>全月附逐块核验码，四个讲解样例另有 240 格原始统计。核验结果单独读取。修改方向、间隔、市场或预算后需要重新核对。切换加词和去词可查看同预算对照。</p>
      <h3>从项目根目录复算当前查档单</h3>
      <pre>python experiments/indexer/query.py ${s.q} samples/december/${s.market||"*"}.qlm.gz --max ${s.minutes} --take ${s.take}${s.model==="IPD"?" --no-word":""} --verify</pre>
      <p>命令行输出 UTC 时间，页面用北京时间。导出的查档单包含所选模型的全部候选，右侧列表筛选只影响查看。</p>
      ${doc("experiments/indexer/复算.md","字段、分数和复现方法")}</div>`);
  });
  Q.views.retrieve=async(opt,host,valid)=>{
    host.innerHTML=loader("正在本地解包 16 份行为月档…");
    const data=await library();
    if(!valid())return;
    const s=active={...data,host,valid,rev:0,q:Object.hasOwn(tasks,opt.q)?opt.q:"AB",
      minutes:gaps.includes(+opt.max)?+opt.max:30,take:limits.includes(+opt.take)?+opt.take:10,
      market:data.overview.assets.includes(opt.market)?opt.market:"",model:opt.model==="IPD"?"IPD":"W"};
    lookup(s);
    select(s,opt.a&&opt.t?opt.a+"-"+opt.t:s.q==="AB"&&s.model==="W"?key(s.examples[0]):"");
    render(s);
  };
})();
