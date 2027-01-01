/* Two reviews, one question. Read the symbols first and only expose labels on request.
   In the archive we average across all tie breaks. The field packets instead
   commit to two actual markets in advance, including their exact tie order. */
(() => {
  "use strict";
  const {$,S,pc,stamp,num,esc,sign,ic,chip,link,doc,help,tip,popup,action,range,tone,clamp,pad}=Q;
  const {top,opts,route,changed,kpi,vals,sections,interval}=Q.value;
  const task=["RV","N","J"];
  const topics={RV:"相对波动 > 1.3 倍",N:"相对笔数 > 1.75 倍",J:"单跳集中度 > 50%"};
  const brief={RV:"每五分钟波动强度与过去一小时比较，两端加 0.1 个历史单位。",N:"每五分钟成交笔数与过去一小时比较，两端加 0.2 个历史单位。",J:"最大一次 15 秒绝对收益，除以全段波动加 0.1 个历史单位。高集中度也可能出现在很小的波动中。"};
  const arms={W:"行为词 W",C:"改价与速度 C",H:"历史水平 H",S:"形态聚类 S"};
  const full={...arms,direct:"单题概率 · 五位",calibrated:"单题档再校准",teacher:"单题概率 · 原值",quiet:"上小时笔数最少",random:"随机两家",joint:"三题共用 2+2+1"};
  const groups={late:"新市场 A　2025.08 – 2026.07",first:"新市场 B　2024.08 – 2025.07",blind:"固定版　2026.12",live:"现场选取　2027.01.01"};
  const rangeText=([l,u],n=2,plus=false)=>{
    const fmt=x=>plus?sign(x,n):num(x,n);
    return fmt(l)+(fmt(l)===fmt(u)?"":" ～ "+fmt(u))
  };
  const printP=p=>pc(p/10000,2);
  const tag=x=>x===null?"未结算":x?"发生":"未发生";
  const difficulty=(q,x)=>q==="J"?pc(x,1):num(x,3)+" 倍";
  let current;
  function snapshot(s){
    const {batch:d,i,t,q,key}=s;
    if(s.live){
      const event=s.rounds[i],r=event.tasks[q],a=r.arms[key];
      return d.assets.map((asset,j)=>({
        j,asset,id:event.ids[key][j],p:a.probabilities[j],y:r.actual?.[j]??null,
        amount:r.quantity?.[j],share:a.chosen.includes(j)?1:0,tie:a.tied.includes(j)&&a.tied.length+a.sure.length>2
      }));
    }
    const block=d.tables[d.month[i]][d.codes.indexOf(key)],k=task.indexOf(q);
    const v=S.row(d.word,i),z=S.row(d.labels,i);
    const rows=d.assets.flatMap((asset,j)=>{
      if(z[j]===16)return [];
      const id=v[j][d.codes.indexOf(key)];
      return [{j,asset,id,p:block[id][k],y:z[j]===8?null:(z[j]>>k)&1}];
    });
    const threshold=rows.map(x=>x.p).sort((a,b)=>b-a)[1];
    const sure=rows.filter(r=>r.p>threshold).length;
    const tied=rows.filter(r=>r.p===threshold).length;
    for(const r of rows){
      r.share=r.p>threshold?1:r.p===threshold?(2-sure)/tied:0;
      r.tie=r.share>0&&r.share<1;
    }
    return rows;
  }
  function seatGrid(s){
    const {t,i,rounds,batch:d,live,q,key,open,mine}=s;
    const rows=s.rows=snapshot(s).sort((a,b)=>b.p-a.p||a.j-b.j);
    const active=rows.filter(r=>r.share>0);
    const sure=active.filter(r=>r.share===1);
    const maybe=active.filter(r=>r.share<1);
    const good=rows.reduce((n,r)=>n+(r.y||0)*r.share,0);
    const unknown=rows.reduce((n,r)=>n+(r.y===null?r.share:0),0);
    const settled=rows.some(r=>r.y!==null);
    const anyTied=rows.some(r=>r.tie);
    const denom=rows.filter(r=>r.y===1).length;
    const label=sure.map(r=>r.asset).join("、");
    const text=maybe.length?(label?label+"　＋　":"")+maybe.length+" 家并列，选 "+(2-sure.length)+" 家":label;
    const ref=live?`<a class="lnk" href="experiments/meaning/shortlist/plans/${t}.json" target="_blank" rel="noopener">原名单 ${ic("external",13)}</a>`:
      `<button class="lnk" data-act="seat-file">${ic("download",14)}本轮明细</button>`;
    const flag=n=>n===1?"选中":n>0?"×"+num(n,2):"";
    const user=rows.filter(r=>mine.includes(r.j));
    const mineLabel=user.map(r=>r.asset).join("、");
    const tally=user.filter(r=>r.y===1).length;
    const miss=user.filter(r=>r.y===null).length;
    const cards=rows.map(r=>`<button type="button" data-act="seat-pick" data-id="${r.j}" aria-pressed="${mine.includes(r.j)}" ${open?"disabled":""} class="two-name ${mine.includes(r.j)?"mine":""} ${r.share?"included":""} ${open?(r.y===1?"good":r.y===null?"empty-result":"lost"):""}">
          <div><b>${mine.includes(r.j)?"✓ ":""}${r.asset}</b><small>${key+pad(r.id)}</small></div>
          <span><strong>${printP(r.p)}</strong><em>${open?tag(r.y):flag(r.share)}</em></span>
          <span class="two-bar"><i style="width:${r.p/100}%"></i></span>
          ${open&&r.amount!=null?`<small>实测 ${difficulty(q,r.amount)}</small>`:""}
        </button>`).join("");
    return `<div class="cardtop"><div class="row wrap"><h2>${stamp(t).slice(0,16)}</h2>
      <span class="meta">${live?"截点后 "+num(rounds[i].delay/1000,1)+" 秒选定":"历史回放"}</span></div>
      <div class="row"><button data-act="seat-step" data-id="-1" class="icon btn small" aria-label="上轮" ${i===0?"disabled":""}>${ic("prev",14)}</button>
       <button data-act="seat-step" data-id="1" class="icon btn small" aria-label="下轮" ${i===rounds.length-1?"disabled":""}>${ic("next",14)}</button></div></div>
      <div class="v-inner">
       <div class="two-selection"><div><small>${live?"当时选定":"模型选取"}　·　${arms[key]}</small><strong>${text}</strong></div>
        <button class="btn primary" data-act="seat-reveal" ${!settled||mine.length===1?"disabled":""}>${ic(open?"replay":"eye",15)}${open?"收起":!settled?"待结算":"揭晓"}</button></div>
       <div class="two-person">
          <span>${mine.length?"我的名单　"+mineLabel:open?"本轮按模型的选择计分":"点两家加入自己的名单，或直接看模型结果。"}</span>
          ${open&&mine.length?`<b>我选中 ${tally} / 2${miss?"，未结算 "+miss+" 家":""}</b>`:mine.length?`<button class="lnk" data-act="seat-reset">已选 ${mine.length} / 2　清空</button>`:open?"":`<button class="lnk" data-act="seat-draw">随机一轮 ${ic("replay",13)}</button>`}
       </div>
       <div class="two-list">${cards}</div>
       <div class="two-caption">${open?`<b>${maybe.length?"模型期望命中":"模型命中"} ${rangeText([good,good+unknown],Number.isInteger(good)&&Number.isInteger(unknown)?0:2)} / 2</b>　 本轮有 ${denom} 家实际发生${rows.some(r=>r.y===null)?"，另有未结算项":""}。`:""}${maybe.length?(open?"并列时用入选概率加权。":"并列者均分名额。每家旁边的数表示入选机会。"):live&&anyTied?"按事前固定的同一顺序打破并列。":brief[q]}</div>
       <div class="two-slider"><span>${num(i+1)} / ${num(rounds.length)}</span><input type="range" aria-label="选择起报轮次" id="two-hour" min="0" max="${rounds.length-1}" step="1" value="${i}">${ref}</div>
      </div>`;
  }
  function clinical(s){
    const {q,key}=s;
    const row=s.batch.stats.tasks[q];
    const a=row.arms.W,p=row.arms[s.ref];
    const info=s.batch.stats;
    const extra=info.unknown?"有 "+num(info.unknown)+" 条结局缺失，分别按最坏和最好情况列范围。":"";
    const c=p.ci;
    const names={C:full.C,H:full.H,S:full.S,direct:full.direct,calibrated:full.calibrated,teacher:full.teacher,quiet:full.quiet,random:full.random};
    const qty=Object.entries(row.arms).map(([k,z])=>`<tr class="${k==="W"?"v-first":k===s.ref?"v-second":""}">
        <td>${k==="W"?full[k]:`<button class="lnk" data-act="seat-arm" data-id="${k}">${full[k]}</button>`}</td>
        <td>${rangeText(z.rate)}</td>
        <td>${rangeText(z.active)}</td>
        <td>${rangeText(z.material)}</td>
       </tr>`).join("");
    const min={RV:"波动至少 100 bp",N:"成交至少 600 笔",J:"最大单跳至少 50 bp"}[q];
    return `<div class="cardtop"><h2>每看 100 次，有几次选对？</h2><span class="meta">${num(info.checks)} 席</span></div>
      <div class="v-inner">
       <div class="two-gain"><div><span>W 比</span><select aria-label="比较名单" id="two-ref">${opts(names,s.ref)}</select></div>
        <strong class="${tone(c[0]>0?1:c[1]<0?-1:0)}">${rangeText(p.delta,2,true)} 次</strong></div>
       <div class="two-ci">配对差的 95% 区间 ${interval(c[0],c[1],2)}　·　${num(info.hours)} 个整点</div>
       <div class="scroll"><table class="v-prices two-table"><thead><tr><th>查看顺序</th><th>全名单</th>
          <th>活跃组 ${help("给所有方法相同的额外名单，只在上小时笔数较多的一半中重新选两家，边界并列保留。")}</th>
          <th>加条件 ${help("保持原来的两个名额不变，只有既命中且"+min+"才计一次。")}</th></tr></thead>
         <tbody>${qty}</tbody></table></div>
       <p>每个整点先选两家，等五分钟再看一小时。最后一列对同一份名单另要求${min}。活跃组按上一小时笔数前一半筛选后独立评估。${extra}</p>
       <p>单一固定目标下专用概率码更为紧凑；面对多任务与临时换题场景，行为词 W 具备更强的跨任务复用能力。${doc("experiments/meaning/attention/README.md","两席研究")}</p>
      </div>`;
  }
  function field(s){
    const d=s.batch,q=s.q;
    const methods={...arms,random:"随机两家"};
    function one(x,name){
      const z=x[q];
      return `<div class="v-chartcap"><h3>${name}</h3><span>${x.rounds} 轮 · ${x.checks} 席 · ${z.events} 个事件</span></div>
      <div class="scroll"><table class="v-prices"><thead><tr><th>用谁的编码</th><th>命中</th><th>漏掉</th><th>并列均分 ${help("换掉预设的并列顺序，按分配概率计算期望命中。")}</th></tr></thead><tbody>
        ${Object.entries(methods).map(([key,title])=>{
          const k=z.arms[key];
          return `<tr class="${key==="W"?"v-first":s.key===key?"v-second":""}"><td>${title}</td><td>${k?k.hits:"—"}</td><td>${k?k.missed:"—"}</td><td>${num(k?k.expected:z.random,2)}</td></tr>`
        }).join("")}</tbody></table></div>`
    }
    return `<div class="cardtop"><h2>名单有没有提前写下</h2>${doc("experiments/meaning/shortlist/先选再看.md","当时的规则")}</div>
      <div class="v-inner two-real">
      ${one(d.hours,"两轮相隔一小时")}
      ${one(d.all,"所有已结算的五分钟更新")}
      <p>每种码分别选两家，同分时用事先约定的顺序。相邻轮次共用 55 分钟行情。${d.issued} / 13 轮准点签发，用于前瞻过程核验。</p></div>`;
  }
  function plug(s){
    const shot=s.live?s.rounds[s.i]:null;
    const href=shot?"#signal?t="+s.t+"&q="+[4,11,20][task.indexOf(s.q)]:"#value?view=reuse&g="+s.g;
    return `<div class="v-tail"><span>${s.live?"一个任务用两席。三道题的名单分别评估。":"历史区间按整组市场同步重抽七天时间块（单指标成组重抽估计）。每种方案均取两个名额，平局均分。"}</span>
        <a class="lnk" href="${href}">${s.live?"核对该轮紧凑报文":"未来还要换题，存什么好？"} ${ic("arrow",14)}</a></div>`;
  }
  function repaint(s){
    const focus=document.activeElement?.id==="two-hour";
    const tmp=document.createElement("div");tmp.innerHTML=seatGrid(s);
    const grid=$("#two-select");
    if(grid.childElementCount){
      for(const k of [".cardtop",".two-selection",".two-person",".two-list",".two-caption",".two-slider>span"]){
        $(k,grid).replaceWith($(k,tmp));
      }
      $("#two-hour").value=s.i;
      const next=$(".two-slider .lnk",tmp);
      $(".two-slider .lnk",grid).replaceWith(next);
    }else{
      grid.innerHTML=tmp.innerHTML;
      $("#two-hour").oninput=e=>turn(s,+e.target.value);
    }
    if(focus)$("#two-hour").focus({preventScroll:true});
    $("#two-footer").innerHTML=plug(s);
  }
  function turn(s,i){
    s.i=clamp(i,0,s.rounds.length-1);s.t=s.live?s.rounds[s.i].t:s.rounds[s.i];s.open=false;s.mine=[];repaint(s);
    try{history.replaceState(null,"",route(s,{t:s.t,show:undefined}))}catch{}
  }
  action("seat-draw",()=>{
    const s=current, n=s.rounds.length;
    if(n>1)turn(s,(s.i+1+Math.floor(Math.random()*(n-1)))%n);
  });
  action("seat-reset",()=>{current.mine=[];repaint(current)});
  action("seat-pick",raw=>{
    const s=current,id=+raw;if(s.open)return;
    if(s.mine.includes(id))s.mine=s.mine.filter(k=>k!==id);
    else s.mine=[...s.mine.slice(-1),id];
    repaint(s);
  });
  action("seat-step",step=>turn(current,current.i+Number(step)));
  action("seat-reveal",()=>{current.open=!current.open;repaint(current)});
  action("seat-arm",k=>changed(current,{ref:k,t:current.t}));
  action("seat-file",()=>{
    const s=current;
    const rows=s.rows.map(r=>[s.t,r.asset,s.key,pad(r.id),s.q,r.p/1e4,r.share,...(s.open?[r.y]:[])]);
    S.csv("QuantLLM-"+s.g+"-"+s.t+"-"+s.q+".csv",[["t","market","code","id","task","probability","selection_probability",...(s.open?["event"]:[])],...rows]);
  });
  sections.seats=async(s,valid)=>{
    current=s;
    s.picker=groups;
    s.g=Object.hasOwn(groups,s.opt.g)?s.opt.g:"late";
    s.live=s.g==="live";
    s.q=Object.hasOwn(topics,s.opt.query)?s.opt.query:"RV";
    s.key=Object.hasOwn(arms,s.opt.arm)?s.opt.arm:"W";
    s.open=s.opt.show==="1";s.mine=[];
    s.batch=await S.file("seats/"+s.g);
    if(!valid())return;
    if(!s.live){
      const fields=s.batch.stats.tasks[s.q].arms;
      s.ref=s.opt.ref!=="W"&&Object.hasOwn(fields,s.opt.ref)?s.opt.ref:"C";
    }
    s.rounds=s.live?s.batch.rounds.filter(r=>r.tasks):s.batch.t;
    s.i=Math.max(0,s.rounds.findIndex(x=>(s.live?x.t:x)===+s.opt.t));
    s.t=s.live?s.rounds[s.i].t:s.rounds[s.i];
    const actions=s.live?doc("experiments/meaning/shortlist/selections.csv","导出名单"):doc("experiments/meaning/attention/actions.csv","全部计分");
    const head=top(s,"只能看两家，你会选谁？","每个市场只收到一个词。同一条消息，换题后重新分配两个名额。蓝框是模型选的。",actions);
    s.host.innerHTML=`<div class="sig v">${head}
      <section class="card v-picker between wrap">
        <label>关心的问题 <select id="two-task">${opts(topics,s.q)}</select></label>
        <label>排名依据 <select id="two-method">${opts(arms,s.key)}</select></label>
      </section>
      <div class="v-grid"><section class="card" id="two-select"></section><section class="card" id="two-stats">${s.live?field(s):clinical(s)}</section></div>
      <div id="two-footer"></div></div>`;
    repaint(s);
    $("#two-task").onchange=e=>changed(s,{query:e.target.value,t:s.t});
    $("#two-method").onchange=e=>changed(s,{arm:e.target.value,t:s.t});
    if(!s.live)$("#two-ref").onchange=e=>changed(s,{ref:e.target.value,t:s.t});
  };
})();
