/* Calibrate each complete strategy on its own settled observations.
 * The four-decimal rows preserve integer percentage thresholds exactly.
 * The loss and the primary interval are from the unrounded, double-precision run. */
(()=>{
  "use strict";
  const {S,ic,esc,$,sign,num,pc,segment,link,doc,stamp,help,action,records,loader}=Q;
  const names={raw:"连续 X",base:"组合 · 去词",ratio:"组合 · 相对波动",word:"组合 · 加词"};
  const green=x=>x>1e-8?"pos":x< -1e-8?"neg":"";
  const delta=(x,d=0)=>x==null?"—":Math.abs(x)<1e-8?"0":sign(x,d);
  const skill=(x,y)=>100*(1-x.brier/y.brier);
  let st;
  function forecast(d){
    const header=`<div class="cardtop between wrap"><h2>给两边相同的校准机会</h2><span class="meta">全样本 Brier，越低越好　·　${num(d.n)} 个可评分市场小时</span></div>`;
    const rows=Object.entries(names).map(([k,label])=>{
      const before=d.before.models[k],after=d.after.models[k];
      const a=skill(before,d.before.models.raw),b=skill(after,d.after.models.raw);
      return `<tr class="${k==="word"?"bgt-emphasis":""}"><td>${label}</td><td>${num(before.brier,7)}</td>
        <td class="${green(a)}">${k==="raw"?"基准":delta(a,3)+"%"}</td>
        <td>${num(after.brier,7)}</td><td class="${green(b)}">${k==="raw"?"基准":delta(b,3)+"%"}</td>
        <td class="${green(skill(after,before))}">${delta(skill(after,before),3)}%</td></tr>`;
    }).join("");
    return `<section class="card">${header}
       <div class="scroll"><table><thead><tr><th>读者</th><th>初始误差</th><th>相对原始 X 降损</th><th>校准后</th>
       <th>相对校准 X 降损</th><th>自身改善</th></tr></thead><tbody>${rows}</tbody></table></div>
       <div class="cardfoot bgt-foot">每个组合保留 ¾ 连续模型的判断。先合成概率，再各用相同方法校准。新一天开始时，只读取已经完成结算的反馈。全部整点均纳入统一校准与评分。
       ${doc("experiments/prior/mechanism/README.md","方法与排序检验")}</div></section>`;
  }
  function measure(s,withInterval=true){
    const {rows:d,cut,arm,mode}=s;
    const t0=d.t[0],n=(d.t[d.n-1]-t0)/3600+1;
    const weight=new Float64Array(n),benefit=new Float64Array(n);
    const target=d.p__word,base=d["p__"+arm],high=d.high;
    const month=d.months.map(m=>({label:m,n:0,counts:[0,0,0,0],saved:0}));
    const edges=d.months.map(m=>Date.parse(m+"-01T00:00:00Z")/1000);
    const count=[0,0,0,0],list=[];
    let ix=0,total=0,actual=0,checks=0,found=0;
    for(let i=0;i<d.n;i++){
      if(mode==="high"&&!high[i]||mode==="low"&&high[i])continue;
      const t=d.t[i],y=d.event[i],a=target[i]>=100*cut,b=base[i]>=100*cut;
      const j=(t-t0)/3600;
      while(ix+1<edges.length && t>=edges[ix+1])ix++;
      month[ix].n++;weight[j]++;
      total++;actual+=y;checks+=b;found+=y*b;
      if(a===b)continue;
      const kind=y?(a?0:1):(a?2:3);
      const saved=(+a-b)*(y*100/cut-1);
      count[kind]++;month[ix].counts[kind]++;month[ix].saved+=saved;benefit[j]+=saved;
      list.push({i,t,y,p:target[i],x:base[i],a,b,kind,high:high[i],saved});
    }
    const hits=count[0]-count[1],extra=hits+count[2]-count[3],saved=hits*100/cut-extra;
    const locked=mode==="all"&&cut===20;
    const ci=locked?d.after.against[arm].ci:withInterval?records.interval(benefit,weight):null;
    return {hits,extra,count,saved,total,actual,checks,found,list,month,ci,locked};
  }
  function plot(m){
    const peak=Math.max(1,...m.month.map(r=>Math.abs(r.saved)));
    return `<div class="cal-plot">${m.month.map(r=>`<span tabindex="0" ${Q.tip(r.label+" · "+num(r.n)+" 次，净省 "+delta(r.saved,2))}>
      <i class="${r.saved<0?"cost":""}" style="height:${53*Math.abs(r.saved)/peak}px;${r.saved<0?"top":"bottom"}:50%"></i>
      <b>${r.label.slice(2).replace("-",".")}</b></span>`).join("")}</div>`;
  }
  function refresh(s,done=true){
    const m=s.current=measure(s,done),d=s.rows;
    const [add,lost,fp,spared]=m.count;
    const diff=m.saved*1000/m.total;
    $("#cal-cut-label").textContent=s.cut+"%";
    $("#cal-avoid").textContent=num(100/s.cut,2);
    const show=(label,x,about)=>`<div><div class="bgt-tag">${label}</div><b>${x}</b><p>${about}</p></div>`;
    $("#cal-changes").innerHTML=show("改变的提醒",num(m.list.length),"样本 "+num(m.total)+"，越线 "+num(m.actual))+
      show("净多查",delta(m.extra),num(m.checks)+" → "+num(m.checks+m.extra))+
      show("净多抓",delta(m.hits),"新抓 "+num(add)+"，丢掉 "+num(lost))+
      show("净节省",`<span class="${green(m.saved)}">${delta(m.saved,m.saved%1?1:0)}</span>`,"核查单位，未扣推理费");
    const ci=m.ci?`[ ${sign(m.ci[0],3)}, ${sign(m.ci[1],3)} ]`:"计算中";
    $("#cal-month").innerHTML=`<div class="cardtop between wrap"><h2>每月净节省</h2><span class="meta">${m.month.filter(r=>r.saved>1e-8).length} / ${m.month.length} 个月为正　·　UTC</span></div>
      <div class="bgt-body">${plot(m)}
      <p class="meta">每千市场小时 ${delta(diff,3)}，95% 区间 ${ci}。${m.locked?"按原始精度及报告的七天时间块复算。":"自选范围，浏览器同步重抽七天块 6,000 次。"} </p></div>`;
    $("#cal-window").innerHTML=`<div class="cardtop"><h2>哪些决定起作用</h2></div>
      <div class="bgt-body"><div class="cal-grid">
       <span>新增命中<b class="pos">${num(add)}</b></span><span>取消后漏报<b class="neg">${num(lost)}</b></span>
       <span>新增误报<b class="neg">${num(fp)}</b></span><span>省下误报<b class="pos">${num(spared)}</b></span></div>
       <div class="cal-sum">(${add} − ${lost}) × ${num(100/s.cut,2)} − (${delta(m.extra)}) = <b>${delta(m.saved,2)}</b></div>
       <p class="meta">比 ${names[s.arm]} 多抓一次可避免 ${num(100/s.cut,2)} 个单位的损失，按理想处置响应基准核算。</p></div>`;
    if(done)history.replaceState(null,"",link("budget",{view:"cal",group:s.group,ref:s.arm,scope:s.mode,cut:s.cut}));
  }
  Q.adjusted=async(parent,opt,header)=>{
    const group=opt.group==="prior"&&QData.pending?.prior?"prior":"transfer";
    const s=st={group,arm:["base","ratio"].includes(opt.ref)?opt.ref:"raw",mode:["high","low"].includes(opt.scope)?opt.scope:"all",
      cut:Q.clamp(Math.round(+opt.cut||20),5,50),...{host:parent.host,valid:parent.valid}};
    Object.assign(parent,{group});
    if(opt.part==="shared"){s.shared=true;return Q.feedback(s,header);}
    s.host.innerHTML=header+loader("读取两套模型校准后的逐行记录");
    const rows=s.rows=await records.read("calibrated/"+group,["t","asset","event","high","p__word","p__raw","p__base","p__ratio"]);
    if(!s.valid())return;
    s.host.innerHTML=header+`<div class="stack bgt">
      ${Q.feedbackTabs(s.group,"cal")}
      ${forecast(rows)}
      <section class="card bgt-body">
        <div class="between wrap bgt-pickers"><label>带词组合 对
          <select id="cal-arm">${Object.entries(names).filter(([k])=>k!=="word").map(([k,name])=>`<option value="${k}" ${s.arm===k?"selected":""}>${name}</option>`).join("")}</select></label>
          ${segment([["all","全部起报"],["low","此前一小时未越线"],["high","此前一小时已越线"]],s.mode,"cal-mode","历史波动")}
        </div>
        <div class="bgt-tune cal-tune"><label for="cal-cut">风险核查门槛 <strong id="cal-cut-label"></strong></label>
          <input id="cal-cut" type="range" step="1" min="5" max="50" value="${s.cut}">
          <span class="meta">一次命中减损 <b id="cal-avoid"></b> 单位</span>
          <button class="lnk" data-act="cal-reset">20% 预设</button></div>
        <div class="bgt-meters" id="cal-changes"></div>
        <div class="between wrap">${doc("experiments/prior/mechanism/决策.md","校准后对账")}<button class="btn small" data-act="cal-export">${ic("download",15)}导出改变的提醒</button></div>
      </section>
      <div class="bgt-split"><section class="card" id="cal-month"></section><section class="card" id="cal-window"></section></div>
      <div class="meta bgt-foot">上表为整个年度组，下方按提醒线及过去状态重算。该分组按起报前一小时是否越线划分，反映即时市场状态。
      导出逐行概率向下保留到 0.01 个百分点，整数百分比核查决定与原始精度相同。评分始终使用原始概率。</div>
     </div>`;
    $("#cal-arm").onchange=e=>{s.arm=e.target.value;refresh(s);};
    $("#cal-cut").oninput=e=>{s.cut=+e.target.value;refresh(s,false);};
    $("#cal-cut").onchange=()=>refresh(s);
    refresh(s);
  };
  action("cal-group",group=>{location.hash=link("budget",st.shared?{view:"cal",group,part:"shared"}:{view:"cal",group,ref:st.arm,scope:st.mode,cut:st.cut});});
  action("cal-mode",(id,el)=>{
    st.mode=id;
    for(const item of el.parentElement.children)item.setAttribute("aria-pressed",String(item===el));
    refresh(st);
  });
  action("cal-reset",()=>{st.cut=20;$("#cal-cut").value=20;refresh(st);});
  action("cal-export",()=>{
    const s=st;
    S.csv("calibrated-"+s.group+"-"+s.arm+"-"+s.cut+".csv",[["asset","origin_utc_seconds","high_prior_hour","event","mix_floor","ref_"+s.arm+"_floor","old_review","new_review","saved_without_machine_cost"],
     ...s.current.list.map(r=>[s.rows.assets[s.rows.asset[r.i]],r.t,r.high,r.y,r.p/1e4,r.x/1e4,+r.b,+r.a,r.saved])]);
  });
})();
