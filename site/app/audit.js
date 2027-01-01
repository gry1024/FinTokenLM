/* Inspect filed forecasts, with both sides evaluated on exactly the same rows.
   No scores in the interactive panels are supplied by the Python score tables. */
(()=>{
  "use strict";
  const {S,D,ic,esc,$,$$,stamp,md,hm,num,sign,pc,pp,bp,sum,mean,clamp,range,tone,word,help,tip,chip,segment,popup,action,doc,link}=Q;
  const P5="project_parity_logistic";
  const config={
    language:["行为续写","续写前瞻",["live"],["risk","up"],"word","base","同一个小时，删掉 W 重新训练，结果会更好吗？"],
    fusion:["两份意见","../prior/现场约定",["live"],["risk"],"quarter","raw","保留 ¾ 连续判断，把 ¼ 交给行为模型，用于核验前瞻流程与概率记录一致性。"],
    changes:["分布变化词","条件变化词前瞻",["live","pair"],["risk"],"x+delta","raw","已知连续量 X，附上预测变化的编号还有用吗？"],
    context:["两项查表","组合前瞻",["live","pair"],["risk","speed"],"past+word","past","已经知道当前的波动或成交档，再给一个行为词有没有帮助？"],
    desk:["共用风险码","两位读者前瞻",["live","pair"],["risk","speed"],P5,"none","只收到同一条 5 位消息，两个接收者各能改善多少？"],
    main:["误差分组","前瞻方案",["live"],["risk"],"error_mix","error_control","保留同一个中心和尺度，值得按市场状态校正误差吗？"],
    r8:["八词校正","校正词前瞻",["live"],["risk"],"revision","trade","对连续模型的每一次预估，八种修正能否让它更接近实际？"],
    network:["整点跨市场消息","../network/prospective/预设",["pair"],["risk"],"B5","X","16 个市场的方向能否补充本地模型？"],
    broadcast:["跨市场广播","广播前瞻",["pair"],["risk"],"community","independent","让另一组市场每五分钟发来一个共同词，能改善当地判断吗？"],
  };
  const title={
    quarter:"¾ 连续 + ¼ 加词",no_word:"¾ 连续 + ¼ 去词",historical:"¾ 连续 + ¼ 形态",
    B5:"学习方向 B5",D5:"简单方向 D5",W:"其他市场的 W",X:"本地连续 X",B:"量化前方向",B_hub:"汇总 B5",B_silence:"不接收消息",Equal:"等权汇总",Count:"下跌家数",
    ...Q.instruments,word_ar:"逐词续写",base_ar:"去词续写",up_word_ar:"逐词续写",up_base_ar:"去词续写",coin:"固定 50%",
    "x+delta":"X + 变化词 Δ","x+order":"X + 顺序词 O","x+order_soft":"X + 顺序向量","x+U":"X + 块内时序 U",path:"路径词",raw_shape:"X + 形态词",raw_soft:"X + 连续预测",
    past:"当前波动档 R","past+word":"R + W","past+shape":"R + 形态","past+vol":"R + 波动预测","past+ratio":"R + 相对强度","past+risk":"R + 越线预测","past+long":"R + 长周期",vol:"仅波动预测",
    n:"当前成交档 N","n+word":"N + W","n+shape":"N + 形态","n+count":"N + 笔数预测","n+n6":"N + 长周期",count:"仅笔数预测",
    none:"仅本地档",w:"原词 W",exchange:"两任务交换码",exact_private:"独立查表",project_local23:"独立 2 + 3",project_local32:"独立 3 + 2",project_local33:"独立 3 + 3",project_local55:"各发 5 位",project_parity:"共用 5 位",project_continuous:"连续双概率",
    trade:"连续成交网络",har:"多周期波动",simple:"双周期波动",error_direct:"直接预测",error_global:"共用误差分布",error_words:"分组误差",error_control:"共用误差混合",error_mix:"分组误差混合",error_soft:"软分组",revision:"八词修正",unbinned:"连续修正",
    community:"收到共同词",independent:"只读本地",exact:"连续广播",silence:"关闭广播",utc:"日内基准",independent_equal:"本地同正则",mean_clock:"同时段更新",scalar:"单项修正",level:"波动广播",direction:"方向广播",common_hour:"共同小时",declines:"下跌",quick:"近期",scrambled:"乱序",
    brief__w_ipd:"只看 I/P/D 摘要",brief__w_bag:"计频与摘要",brief__w_slope:"词义趋势与摘要",brief__vol_slope:"波动趋势与摘要",brief__shape_slope:"形态趋势与摘要",lang__w_last:"只看末词",lang__w_bag:"词频",lang__w_slope:"词义趋势",lang__vol_slope:"波动趋势",lang__shape_slope:"形态趋势",
  };
  const targets={risk:"波动越线",speed:"成交加速",up:"净上涨"};
  const states={settled:"已核验",sealed:"等结果",late:"迟报",absent:"缺报",future:"未到",open:"窗口内"};
  const scopeNames={live:"A 组 · 16",pair:"B 组 · 16",both:"共同轮次 · 32"};
  const per=10;
  const file=(kind,g)=>g+(["main","broadcast"].includes(kind)?"":"_"+kind);
  const form=(choices,id,cls,attr="")=>`<select class="${cls}" ${attr}>${choices.map(([key,v])=>`<option value="${esc(key)}" ${key==id?"selected":""}>${esc(v)}</option>`).join("")}</select>`;
  const bykey=(s,k)=>s.trial==="main"&&k==="word"?"256 词":s.trial==="context"&&k==="word"?"只看 W":
    s.trial==="desk"&&k.endsWith("_logistic")?(title[k.replace("_logistic","")]||k)+" · 校准":
    k.endsWith("_continuous")&&k!=="project_continuous"?(title[k.replace("_continuous","")]||k)+" · 连续":
    (title[k]||k)+(s.trial==="desk"&&!["none","project_continuous","raw"].includes(k)&&!k.includes("__")?" · 平滑":"");
  const clock=(ms)=>stamp(ms/1000).slice(5)+"."+String(ms%1000).padStart(3,"0");
  const describe=(row,task)=>task==="up"?sign(row.net,2)+" bp":task==="speed"?num(row.ratio,3)+" ×":bp(row.rv,2);
  const line=(row,task)=>task==="up"?"约 0 bp":task==="speed"?"1.750 ×":bp(row.gate,2);
  const avg=(rows,k)=>mean(rows.map(r=>r[k]));
  const signPc=(x,d=1)=>x==null?"—":sign(x,d)+"%";
  function columns(s,db){
    const tax=s.task+"__";
    const pairs=[];
    for(const [j,k] of db.columns.entries()){
      if(j<4+db.codes.length||k.startsWith("q90_"))continue;
      if(s.task==="up"?k.startsWith("up_"):k.startsWith("up_")===false){
        if(["context","desk"].includes(s.trial)){
          if(k.startsWith(tax))pairs.push([k.slice(tax.length),j]);
          else if(s.task==="risk"&&/^(brief|lang)__/.test(k))pairs.push([k,j]);
        }else pairs.push([k,j]);
      }
    }
    if(s.task==="up")pairs.push(["coin",-1]);
    return new Map(pairs);
  }
  function read(s,opt){
    const c=s.conf;
    s.cols=columns(s,s.dbs[0]);
    const defaults=s.task==="up"?["up_word_ar","up_base_ar"]:s.trial==="context"&&s.task==="speed"?["n+word","n"]:[c[4],c[5]];
    [s.left,s.right]=[opt.l,opt.r].map((k,j)=>s.cols.has(k)?k:defaults[j]);
    if(s.left===s.right)s.right=[...s.cols.keys()].find(k=>k!==s.left);
    const ix=[s.left,s.right].map(k=>s.cols.get(k));
    s.rows=[];s.groups=[];
    const start=Math.max(...s.meta.map(d=>d.start)),end=Math.min(...s.meta.map(d=>d.last));
    const mask=s.meta.map(d=>new Map(Object.entries(d.status).flatMap(([k,vs])=>vs.map(t=>[t,k]))));
    for(let t=start;t<=end;t+=300){
      if(s.mode==="hour"&&t%3600!==0)continue;
      const status=mask.map(x=>x.get(t));
      const state=["absent","late","future","open","sealed","settled"].find(k=>status.includes(k));
      const rows=[];
      if(["settled","sealed"].includes(state))for(const db of s.dbs){
        const rec=db.records[t];
        for(const [i,values] of rec.rows.entries()){
          const [rv,net,count,ratio]=values;
          const a=db.assets[i],gate=db.gates[i],mature=state==="settled";
          const [p,q]=ix.map(j=>j===-1?.5:values[j]);
          const y=!mature?null:+(s.task==="up"?net>db.units[i]*1e-5:s.task==="speed"?ratio>1.75:rv>gate);
          const diff=!mature?null:(q-y)**2-(p-y)**2;
          const item={a,i,t,rv,net,count,ratio,gate,p,q,y,db,rec,diff,values,state,id:s.rows.length};
          s.rows.push(item);rows.push(item);
        }
      }
      s.groups.push({t,state,rows,diff:state==="settled"?avg(rows,"diff"):null});
    }
    s.closed=s.rows.filter(x=>x.y!==null);
  }
  function summary(rows,cut,key){
    if(!rows.length)return null;
    const flags=rows.filter(r=>r[key]>=cut),hit=sum(flags.map(x=>x.y));
    return {mu:avg(rows,key),score:mean(rows.map(x=>(x[key]-x.y)**2)),hit,extra:flags.length-hit,miss:sum(rows.map(x=>x.y))-hit};
  }
  function compare(rows){
    const cut=M.cut/100, a=summary(rows,cut,"p"), b=summary(rows,cut,"q");
    return {a,b,gain:b?.score>0?100*(1-a.score/b.score):null};
  }
  let M;
  function navigate(opt={}){
    const s=M;
    const now={trial:s.trial,scope:s.scope,mode:s.mode,task:s.task,l:s.left,r:s.right,cut:s.cut,...opt};
    if(!opt.trial&&!opt.scope&&!opt.mode){
      if(s.time)now.t=s.time;
      if(s.symbol)now.a=s.symbol;
    }
    if(opt.trial)for(const k of ["scope","task","l","r","cut"])delete now[k];
    else if(opt.task)for(const k of ["l","r","cut"])delete now[k];
    const hash=link("audit",now);
    if(hash!==location.hash)location.hash=hash;
  }
  function heading(s){
    const c=s.conf,dates=s.meta[0],opts=Object.keys(config).map(id=>[id,config[id][0]]);
    const choices=[...s.cols.keys()].map(k=>[k,bykey(s,k)]);
    return `<div class="page-head"><div><h1>前瞻核验</h1><p>先发预报，目标小时结束后逐条对账。归档至北京时间 ${md(s.index.until)}。</p></div>
      <div class="row wrap"><button class="btn" data-act="audit-log">${ic("receipt")} 签发清单</button>
      <a class="btn" href="#live">${ic("radar")} 试一轮</a></div></div>
      <div class="check-top between wrap">
        <div class="row wrap">${form(opts,s.trial,"check-trial",'aria-label="实验"')}
          ${c[2].length>1?segment(["both","live","pair"].map(k=>[k,scopeNames[k]]),s.scope,"audit-g"):'<span class="meta">'+scopeNames[s.scope]+' 个市场</span>'}
        </div>
        <div class="row wrap">${c[3].length>1?segment(c[3].map(k=>[k,targets[k]]),s.task,"audit-task"):""}
          ${s.trial==="network"?chip("仅整点"):segment([["hour","整点"],["all","每五分钟"]],s.mode,"audit-mode")}</div>
      </div>
      <div class="card check-main">
        <div class="cardtop"><div class="row wrap"><span class="check-key blue"></span>
          ${form(choices,s.left,"check-left",'aria-label="预测方法"')}<button class="btn quiet icon" data-act="audit-swap" aria-label="调换两种方法">${ic("swap")}</button>
          <span class="check-key grey"></span>${form(choices,s.right,"check-right",'aria-label="比较基准"')}</div>
          ${doc("docs/"+c[1]+".md","看当时的约定")}
        </div>
        <div id="check-focus"></div><div id="check-scores"></div>
        <div id="check-calendar">${calendar(s)}</div>
      </div>`;
  }
  function scorePanel(s){
    const use=s.closed.filter(r=>(!s.time||r.t===s.time)&&(!s.symbol||s.symbol===r.a));
    const {a,b,gain}=compare(use),n=use.length,occ=sum(use.map(x=>x.y));
    if(!a)return `<div class="empty">尚无可核验的${s.mode==="hour"?"整点":"窗口"}。等结算回执到达后才计分。</div>`;
    const both=(k,fn)=>`<div><b>${fn(a[k])}</b><small>${fn(b[k])}</small></div>`;
    const pill=`<span class="label-pair"><span>${bykey(s,s.left)}</span><span>${bykey(s,s.right)}</span></span>`;
    return `<div class="check-stats">
      <div><span>${s.time?hm(s.time)+" 起报":"已核验"} · ${targets[s.task]}</span><h2>${num(occ)} <small>/ ${num(n)}</small></h2><em>实际发生率 ${pc(occ/n)}</em></div>
      <div><span>${n===1?"当时的预报":"平均预报"}</span>${both("mu",x=>pc(x,2))}</div>
      <div><span>概率误差 ${help("Brier 为预报概率与真实的 0 或 1 之差的平方均值，越小越好。")}</span>${both("score",x=>num(x,5))}</div>
      <div><span>${n===1?"两项误差之差":"相对降损"} ${help("以灰色方法为基准，按未取整的误差计算。正数表示蓝色方法的概率误差更小。")}</span><h2 class="${tone(gain)}">${n===1?sign(b.score-a.score,5):signPc(gain,2)}</h2><em>${n===1?"单轮观测":"按同一批预报"}</em></div>
      <div class="check-count"><span>${s.cut}% 提醒线 · 命中 / 误报 / 漏报</span><div>${[a,b].map((k,i)=>`<${i?"small":"b"}>${num(k.hit)} <i>/</i> ${num(k.extra)} <i>/</i> ${num(k.miss)}</${i?"small":"b"}>`).join("")}</div></div>
      </div>`;
  }
  function calendar(s){
    const n=k=>s.groups.filter(d=>d.state===k).length,ready=n("settled"),all=ready+n("sealed");
    const entries=s.groups;
    const span=Math.max(1e-9,...entries.map(d=>Math.abs(d.diff||0)));
    const info=d=>`${md(d.t)} 截止 · ${states[d.state]}${d.diff===null?"":"\n误差之差 "+sign(d.diff,6)+"\n"+sum(d.rows.map(r=>r.y))+" / "+d.rows.length+" 发生"+targets[s.task]}`;
    const hours=s.mode==="hour";
    return `<div class="cal-body"><div class="between wrap"><h3>${hours?"逐小时对照":"五分钟滚动对照"} <span class="meta" id="audit-time"></span></h3>
      <div class="row meta wrap">${ready} 已核验 · ${n("sealed")} 待结算 · ${n("absent")+n("late")} 缺报${n("future")?" · "+n("future")+" 未到":""}${n("open")?" · "+n("open")+" 写入中":""} · 共 ${entries.length} 轮</div></div>
      <div class="scroll"><div class="cal-track ${hours?"hours":"all"}" style="--count:${entries.length};--min:${Math.max(510,entries.length*(hours?35:4))}px">
      ${entries.map((d,j)=>`<button class="cal-cell ${d.state} ${d.diff>0?"ahead":d.diff<0?"behind":"tie"}" ${tip(info(d))} aria-label="${esc(info(d))}" data-act="audit-pick" data-id="${d.t}" aria-pressed="false">
        <span>${hours||j===0||d.t%7200===0?hm(d.t).slice(0,hours?2:5):""}</span>
        <div>${d.diff===null?`<em>${hours&&d.state!=="future"?d.state==="sealed"?"待":"缺":""}</em>`:`<i style="height:${Math.max(.6,Math.abs(d.diff)/span*46)}%"></i>`}</div>
      </button>`).join("")}</div></div>
      <div class="between wrap"><div class="row wrap meta">
        <span class="row"><i class="check-key green"></i>蓝方误差较小</span><span class="row"><i class="check-key red"></i>较大</span>
        <span class="row"><i class="check-key miss"></i>缺报</span>
      </div><button class="lnk" data-act="audit-pick" data-id="0" id="audit-clear">选择一轮查看明细 ${ic("down",13)}</button></div></div>
      <div class="cardfoot"><span>${hours?"整点目标窗口首尾相接，记录该连续前瞻窗口的逐小时表现。":"每两轮目标窗口重叠 55 分钟，用于展示滚动更新轨迹；独立小时评估见整点模式。"}${s.scope==="both"?" 只比较两组同时有效的轮次。":""}</span>
      <a class="lnk" href="#lab">查看跨月复验 ${ic("next",13)}</a></div>`;
  }

  const types={all:"全部结果",hit:"命中",miss:"漏报",fp:"误报",changed:"改变判断",saved:"省下误报",lost:"失去命中",add:"新增命中",hurt:"新增误报",pending:"待结算"};
  function verdict(r,s){
    if(r.y===null)return "pending";
    const a=r.p>=s.cut/100,b=r.q>=s.cut/100;
    return a===b?r.y?a?"hit":"miss":a?"fp":"no":r.y?a?"add":"lost":a?"hurt":"saved";
  }
  function choose(s){
    const cut=s.cut/100;
    const match=s.rows.filter(r=>(!s.time||r.t===s.time)&&(!s.symbol||s.symbol===r.a));
    const counts={};
    for(const r of match){
      const k=verdict(r,s);
      for(const id of ["all",k,...(["saved","lost","add","hurt"].includes(k)?["changed"]:[]),
        ...(k==="add"?["hit"]:k==="lost"?["miss"]:k==="hurt"?["fp"]:[])])counts[id]=(counts[id]||0)+1;
    }
    const selected=match.filter(r=>{
      const v=verdict(r,s);
      return s.filter==="all"||s.filter===v||s.filter==="hit"&&v==="add"||s.filter==="miss"&&v==="lost"||s.filter==="fp"&&v==="hurt"||s.filter==="changed"&&r.y!==null&&(r.p>=cut)!==(r.q>=cut);
    });
    selected.sort((a,b)=>{
      if(s.sort==="latest")return b.t-a.t||b.p-a.p;
      if(s.sort==="risk")return b.p-a.p||b.t-a.t;
      if(s.sort==="revise")return Math.abs(b.p-b.q)-Math.abs(a.p-a.q);
      if((a.diff===null)!==(b.diff===null))return a.diff===null?1:-1;
      return (s.sort==="worst"?1:-1)*(a.diff-b.diff);
    });
    s.selected=selected;s.counts=counts;
    s.pages=Math.max(1,Math.ceil(selected.length/per));s.pg=clamp(s.pg,0,s.pages-1);
  }
  function movement(r){
    const x=r.q*100,y=r.p*100;
    return `<span class="audit-points" ${tip("灰色基准 "+pc(r.q,3)+" → 蓝色方法 "+pc(r.p,3)+"\n横轴为 0% 至 100%")}>
      <i style="left:${Math.min(x,y)}%;width:${Math.abs(x-y)}%"></i><b style="left:${x}%"></b><em style="left:${y}%"></em>
      </span>`;
  }
  function shortcuts(s,r){
    if(s.trial==="language")return link("write",{a:r.a,t:r.t,cut:s.cut,show:1});
    if(s.trial==="desk")return link("desk",{g:r.db.group,t:r.t,a:r.a});
    return null;
  }
  function resultLine(r,s){
    const v=verdict(r,s),open=shortcuts(s,r),score=r.diff;
    const label=v==="no"?"未触发":types[v],tint=["add","saved","hit"].includes(v)?"good":["fp","miss","hurt","lost"].includes(v)?"warn":"";
    return `<tr>
      <td><button data-act="audit-row" data-id="${r.id}" class="table-link">${md(r.t)} ${ic("next",12)}</button></td>
      <td class="left"><b>${r.a}</b></td>
      ${s.trial==="language"?`<td>${word(r.values[7],20)}</td>`:""}
      <td><b class="accent">${pc(r.p,2)}</b></td><td class="quiet-text">${pc(r.q,2)}</td>
      <td>${movement(r)}</td>
      <td class="${r.y?"neg":""}">${r.y==null?"—":describe(r,s.task)}</td>
      <td>${line(r,s.task)}</td><td>${chip(label,tint)}</td>
      <td class="${tone(score)}">${sign(score,5)}</td>
      <td>${open?`<a class="lnk" href="${open}">${s.trial==="desk"?"拆包":"重跑"} ${ic("arrow",13)}</a>`:
          `<button class="lnk" data-act="audit-row" data-id="${r.id}">查回执</button>`}</td></tr>`;
  }
  function details(s){
    choose(s);
    const rows=s.selected.slice(s.pg*per,(s.pg+1)*per);
    const possible=s.dbs.flatMap(d=>d.assets).sort(),counts=s.counts;
    const ctl=["saved","add","lost","hurt"].map((k,j)=>`<button data-act="audit-kind" data-id="${k}" aria-pressed="${s.filter===k}"><b class="${j<2?"pos":"neg"}">${num(counts[k]||0)}</b> ${types[k]}</button>`).join("");
    const opts=Object.entries(types).map(([k,v])=>[k,v+" · "+num(counts[k]||0)]);
    const denom=`<div class="row wrap meta"><span class="check-key blue"></span>${bykey(s,s.left)}<span class="check-key grey"></span>${bykey(s,s.right)}</div>`;
    const block=s.groups.find(g=>g.t===s.time);
    return `<div class="cardtop">
       <div class="row wrap"><h2>${s.time?md(s.time)+" 起报":"逐条核验"}</h2>${s.time?`<button class="lnk" data-act="audit-pick" data-id="0">全部时点 ${ic("close",12)}</button>`:""}</div>
       <div class="row"><label for="audit-cut" class="meta">提醒线</label>
          <input id="audit-cut" type="range" min="1" max="95" value="${s.cut}" step="1" style="width:126px">
          <b id="audit-cut-val">${s.cut}%</b></div></div>
       <div class="audit-action">${ctl}</div>
       <div class="between wrap checks">
          <div class="row wrap">${form([["","所有市场"],...possible.map(a=>[a,a])],s.symbol,"audit-symbol",'aria-label="市场"')}
          ${form(opts,s.filter,"audit-filter",'aria-label="筛选"')}
          ${form([["latest","最近签发"],["best","改善最大"],["worst","低于对照最多"],["revise","改动最大"],["risk","预报最高"]],s.sort,"audit-sort",'aria-label="排序"')}</div>
          <button data-act="audit-export" class="btn small" ${rows.length?"":"disabled"}>${ic("download",14)} 导出 ${num(s.selected.length)} 行</button>
       </div>
       ${rows.length?`<div class="scroll"><table class="audit-grid"><thead><tr><th>行情截止</th><th class="left">市场</th>
       ${s.trial==="language"?"<th>末词</th>":""}<th class="accent">预报</th><th>基准</th><th class="center">概率调整</th><th>实际</th>
       <th>目标线</th><th>提醒判定</th><th>误差减少 ${help("基准与预测的单条 Brier 之差。正值表示预测比基准更接近真实的 0 或 1。")}</th><th></th></tr></thead>
       <tbody>${rows.map(x=>resultLine(x,s)).join("")}</tbody></table></div>`:
        `<div class="empty">${block&&!block.rows.length?states[block.state]+"，此轮没有有效预报。":"筛选内没有匹配记录。"}</div>`}
       <div class="cardfoot">${denom}<div class="row">
         <button data-act="audit-turn" data-id="-1" class="btn icon small" aria-label="上一页" ${!s.pg?"disabled":""}>${ic("prev")}</button>
         ${s.pg+1} / ${s.pages}
         <button data-act="audit-turn" data-id="1" class="btn icon small" aria-label="下一页" ${s.pg+1>=s.pages?"disabled":""}>${ic("next")}</button>
       </div></div>`;
  }
  function ledgerNote(s){
    return `<section class="card pad stack tight"><h3>什么算提前报出</h3>
       <p class="meta">先把输入和预报落盘，再取交易所时间。这个时间必须早于目标小时起点，最迟为行情截止后 5 分钟。行情在该目标小时结束后另行结算。全部签发原件、SHA-256 哈希与交易所报时均持久化留存，支持完整回溯核验。</p>
       ${s.dbs.map((db,i)=>{
         const k=s.meta[i],p=db.folder;
         return `<div class="row between wrap meta"><span>${scopeNames[db.group]} 个市场 · 已签发 ${k.sealed} 轮 · 签发延迟中位数 ${num(k.lag[0],1)} 秒</span>
             <span class="row wrap">${doc(p+"/spec.json","封存方案")}
               <a class="lnk" href="data/results/forward/${db.csv}.csv.gz" download>${ic("download",14)} 原始表格</a></span></div>`;
       }).join("")}</section>`;
  }
  function renderRows(){
    const s=M;
    $("#check-rows").innerHTML=details(s);
    for(const key of ["symbol","filter","sort"])$(".audit-"+key).onchange=e=>{
      s[key]=e.target.value;s.pg=0;
      if(key==="symbol")update();else renderRows();
    };
    const slider=$("#audit-cut");
    slider.oninput=()=>$("#audit-cut-val").textContent=slider.value+"%";
    slider.onchange=()=>{s.cut=+slider.value;s.pg=0;update();$("#audit-cut").focus({preventScroll:true});};
  }
  function update(){
    const s=M;
    const item=s.time&&s.symbol?s.rows.find(x=>x.t===s.time&&x.a===s.symbol):null;
    $("#check-focus").innerHTML=!s.symbol&&!s.time?"":`<div class="check-spot between wrap">
       <div class="row wrap"><b>${s.symbol||"全组"} · ${s.time?md(s.time):"所有时点"}</b>
        ${item?`<span>${item.y===null?"等待结算":"实际 "+describe(item,s.task)+" · "+(item.y?"发生":"未发生")}</span>
        <button data-act="audit-row" data-id="${item.id}" class="lnk">查这条回执 ${ic("receipt",14)}</button>`:""}</div>
       <div class="row wrap">${s.mode==="all"?`<a class="lnk" href="${link("audit",{trial:s.trial,scope:s.scope,task:s.task,l:s.left,r:s.right,cut:s.cut,mode:"hour"})}">看整点总分 ${ic("next",13)}</a>`:""}
        <button class="lnk" data-act="audit-clear-all">清除选择 ${ic("close",13)}</button></div>
       </div>`;
    $("#check-scores").innerHTML=scorePanel(s);
    $$(".cal-cell").forEach(e=>e.setAttribute("aria-pressed",String(+e.dataset.id===s.time)));
    $("#audit-time").textContent=(s.symbol?"整组各市场　":"")+(s.time?md(s.time):"");
    $("#audit-clear").textContent=s.time?"看全部时点 ×":"选择一轮查看明细 ↓";
    renderRows();
  }
  function mount(s){
    s.host.innerHTML=heading(s)+`<section class="card" id="check-rows"></section>${ledgerNote(s)}`;
    $(".check-trial").onchange=e=>navigate({trial:e.target.value});
    $(".check-left").onchange=e=>navigate({l:e.target.value,r:e.target.value===s.right?s.left:s.right});
    $(".check-right").onchange=e=>navigate({r:e.target.value,l:e.target.value===s.left?s.right:s.left});
    update();
  }
  action("audit-mode",mode=>navigate({mode}));action("audit-g",scope=>navigate({scope}));action("audit-task",task=>navigate({task}));
  action("audit-swap",()=>navigate({l:M.right,r:M.left}));
  action("audit-clear-all",()=>{M.time=0;M.symbol="";M.filter="all";M.pg=0;update();});
  action("audit-pick",id=>{
    const s=M;s.time=s.time===+id?0:+id;s.filter="all";s.pg=0;
    update();if(!+id&&!s.time&&$("#check-rows").getBoundingClientRect().top>innerHeight*.6)$("#check-rows").scrollIntoView({block:"center"});
  });
  action("audit-kind",id=>{M.filter=M.filter===id?"all":id;M.pg=0;renderRows();});
  action("audit-turn",id=>{M.pg+=+id;renderRows();});
  action("audit-export",()=>{
    const s=M;
    S.csv("QuantLLM-"+s.trial+"-"+s.task+".csv",[["group","asset","origin_unix","issued_ms","observed_ms","p_"+s.left,"p_"+s.right,"alert_probability","task","event","rv_bp","gate_bp","net_bp","speed","brier_saved","pred_sha256"],
    ...s.selected.map(r=>[r.db.group,r.a,r.t,r.rec.issued,r.rec.observed,r.p,r.q,s.cut/100,s.task,r.y,r.rv,r.gate,r.net,r.ratio,r.diff,r.rec.hash])]);
  });
  action("audit-row",id=>{
    const s=M,r=s.rows[+id],d=r.db,p=d.folder,t=r.t,c=r.rec,goal=t+300,end=t+3900;
    const codes=d.codes.map((k,j)=>k+" "+r.values[4+j]).join(" · ");
    const ref=p+(d.key==="r8"?"/":"/calls/")+t+".json",open=shortcuts(s,r);
    const items=[
      ["行情截至",stamp(t)],["落盘后取得交易所时间",clock(c.issued)],["距离开窗还剩",num(goal-c.issued/1000,3)+" 秒"],
      ["目标小时",md(goal)+" 至 "+md(end)],["取得结局",c.observed?clock(c.observed):"尚未结算"],
      [bykey(s,s.left),pc(r.p,4)],[bykey(s,s.right),pc(r.q,4)],["目标线",line(r,s.task)],
      ["真实结果",r.y===null?"—":describe(r,s.task)+" · "+(r.y?"发生":"未发生")],
      ["单条 Brier 差",sign(r.diff,7)]
    ];
    popup(r.a+" / USDT · "+targets[s.task],`<div class="receipt-lines">${items.map(([k,v])=>`<div><span>${k}</span><b>${v}</b></div>`).join("")}</div>
      ${codes?`<p class="meta">${codes}</p>`:""}<p class="meta">预测文件 SHA-256</p><code class="audit-hash">${c.hash}</code>
      <div class="footer wrap">${doc(ref,"签发记录")}${c.observed?doc(d.group+"/actual/"+t+".json","结算回执"):""}
        ${open?`<a href="${open}" class="btn primary">${s.trial==="desk"?"拆开这条消息":"重跑这个小时"} ${ic("arrow")}</a>`:""}</div>`);
  });
  action("audit-log",()=>{
    const s=M;
    const r=Object.entries(s.index.trials).map(([k,d])=>{
      const [g,tag]=k.split("_"),kind=tag||(g==="live"?"main":"broadcast");
      const missed=[...(d.status.late||[]),...(d.status.absent||[])].sort((a,b)=>a-b);
      return `<tr><td><a class="table-link" href="${link("audit",{trial:kind,scope:g})}">${g==="live"?"A":"B"} · ${config[kind][0]}</a></td><td>${d.plan}</td><td>${d.sealed}</td><td>${d.settled}</td>
        <td>${missed.length}</td><td>${d.main_mature} / ${d.main_plan}</td></tr>`;
    });
    popup("所有预报的签发情况",`<div class="scroll"><table><thead><tr><th>方案与市场组</th><th>计划</th><th>有效</th><th>核验</th><th>缺报</th><th>整点核验</th></tr></thead><tbody>${r.join("")}</tbody></table></div>
       <p class="meta">A 和 B 是互不相同的两组市场。各方案内模型、起报时点与验证目标均预先锁定，过程透明可复现。表内单位是轮次，同一时段的多份方案共用行情。缺报含迟报。尚未到起报时间的计划不记缺报。</p>
       <div class="footer">${doc("data/results/forward/scores.json","分项得分") }${doc("data/results/forward/desk.json","共用码得分")}${doc("experiments/network/prospective/ledger/score.json","跨币得分")}</div>`);
  });
  Q.views.audit=async(opt,host,valid)=>{
    const trial=Object.hasOwn(config,opt.trial)?opt.trial:"language",conf=config[trial],groups=conf[2],tasks=conf[3];
    const scope=groups.includes(opt.scope)?opt.scope:groups.length>1?"both":groups[0];
    const task=tasks.includes(opt.task)?opt.task:tasks[0],mode=trial!=="network"&&(opt.mode==="all"||(!opt.mode&&Number.isInteger(+opt.t)&&+opt.t%3600!==0))?"all":"hour";
    const keys=(scope==="both"?groups:[scope]).map(g=>file(trial,g));
    const [index,...dbs]=await Promise.all(["index",...keys].map(k=>S.file("ledger/"+k)));
    if(!valid())return;
    const s=M={trial,conf,host,index,scope,task,mode,dbs,meta:keys.map(k=>index.trials[k]),cut:clamp(Math.round(+opt.cut||(task==="up"?50:20)),1,95),
      symbol:"",filter:"all",sort:"latest",pg:0,time:0};
    read(s,opt);
    if(s.groups.some(x=>x.t===+opt.t))s.time=+opt.t;
    if(dbs.some(d=>d.assets.includes(opt.a)))s.symbol=opt.a;
    mount(s);
    if(s.time){
      const focus=$('.cal-cell[aria-pressed="true"]');
      if(focus){
        const pane=focus.closest(".scroll");
        pane.scrollLeft+=focus.getBoundingClientRect().left-pane.getBoundingClientRect().left-pane.clientWidth/2;
      }
    }
  };
})();
