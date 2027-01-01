/* Paired, archived market observations. No test-period fitting in this view. */
(() => {
  "use strict";
  const {S,$,$$,pc,ic,doc,esc,help,tip,chip,link,action,num,stamp,sign,tone,pad,clamp,range,popup}=Q;
  const labels={stack:"已有连续模型",seats:"两个名额",reuse:"换个问题",timing:"预测多远",clock:"整点校准",grammar:"词的顺序",alphabet:"只留编号"};
  const groups={late:"新市场 A　2025.08 – 2026.07",first:"新市场 B　2024.08 – 2025.07",blind:"固定版　2026.12"};
  const opts=(items,id)=>Object.entries(items).map(([k,v])=>`<option value="${k}" ${String(k)===String(id)?"selected":""}>${v}</option>`).join("");
  function vals(n,def,min,max){
    return n!==undefined&&Number.isFinite(+n)?clamp(Math.round(+n),min,max):def
  }
  function route(s,x={}){
    return link("value",{...s.opt,view:s.view,g:s.g,page:undefined,...x});
  }
  const changed=(s,x)=>{location.hash=route(s,x)};
  function top(s,h,sub,actions=""){
    const list=Object.keys(labels).filter(v=>Q.value.sections[v]&&(v!=="alphabet"||s.data.alphabet));
    const keepFixed=v=>s.g==="summer"&&["stack","alphabet"].includes(v);
    const pick=s.picker||(s.view==="reuse"?groups:{late:groups.late,first:groups.first});
    return `<header class="page-head"><div><h1>${h}</h1><p>${sub}</p></div><div class="row wrap">${actions}</div></header>
    <div class="between wrap sig-controls"><nav class="sig-tabs">${list.map(v=>`<a href="${link("value",{view:v,g:keepFixed(v)?"summer":v==="clock"?"transfer":v==="grammar"?"cohort":s.g==="first"?"first":s.g==="blind"&&["seats","reuse"].includes(v)?"blind":"late"})}" ${v===s.view?'aria-current="page"':""}>${labels[v]}</a>`).join("")}</nav>
    <select id="v-group" aria-label="市场和年份">${opts(pick,s.g)}</select></div>`;
  }
  function kpi(label,main,sub="",color=""){
    return `<div><span>${label}</span><b class="${color}">${main}</b><small>${sub}</small></div>`
  }
  const interval=(a,b,n=3)=>"["+num(a,n)+", "+num(b,n)+"]";
  const pct=(x,n=3)=>sign(x,n)+"%";
  const refs={base:"原组合",S:"加形态 S",R:"加波动档 R",C:"加手工码 C"};
  const changes={plus:"多抓到",lost:"漏掉",up:"新增误报",down:"撤掉误报"};
  const signs={plus:1,lost:-1,up:-1,down:1};
  const control={cheap:"三项 · 连续成交、HAR、逻辑回归",without:"五项 · 再加去词与相对波动序列"};
  const aux={X:"连续成交",HAR:"三尺度 HAR",LR:"逻辑回归",BASE:"去词模型",ratio:"波动序列",LRW:"末词回归",LRS:"形态回归",LRC:"手工回归",LRR:"波动档回归"};
  const hue={X:"#4762c6",HAR:"#80aac8",LR:"#8dc9c2",BASE:"#9daabd",ratio:"#db9a57",LRW:"#7351b9",LRC:"#548e7b",LRS:"#548e7b",LRR:"#548e7b"};
  function composition(m,name){
    const items=Object.keys(hue).filter(k=>m[k]>0);
    return `<div class="v-alloy"><span>${name}</span><div><div class="v-stack">${items.map(k=>`<i style="width:${100*m[k]}%;background:${hue[k]}" ${tip(aux[k]+" "+pc(m[k],3))}></i>`).join("")}</div>
      <div class="v-names">${items.map(k=>`<span><i style="background:${hue[k]}"></i>${aux[k]} ${m[k]<.001?"<0.1%":pc(m[k])}</span>`).join("")}</div>
    </div></div>`;
  }
  function allocation(s){
    const {r,which}=s;
    const net=r.stats.models.find(row=>row.model===s.left);
    const old=r.stats.models.find(row=>row.model===s.right);
    return `<section class="card v-weights">
       <div class="cardtop"><h2>谁在影响这份预报</h2><button class="lnk" data-act="v-method">怎么算权重 ${ic("info",14)}</button></div>
       <div class="v-inner">
         ${composition(old,refs[which])}
         ${composition(net,"加末词 W")}
         <p>这里是每日权重的平均值。末词回归只比三尺度逻辑回归多读一个 W。${s.g==="summer"?"固定 7 月词表与读者，四个月不重训。":"每月单独学词。"}每天只按此前已结算的成绩分配权重。</p>
       </div></section>`;
  }
  function effects(s){
    const {r}=s;
    const x=s.test=r.stats.pairs.find(q=>q.candidate===s.left&&q.reference===s.right);
    const z=r.stats.adjusted.find(q=>q.candidate===s.left&&q.reference===s.right);
    const both=z?(s.g==="summer"?(z.passed?"四个月合计改善":"待进一步检验"):(z.passed?"两批均改善":"待进一步检验")):"补充比较";
    const sub=z?"五项校正 p = "+num(z.holm,4):"未纳入五项校正";
    const gain=x.reduction;
    return `<section class="card v-effects">
      <div class="cardtop"><h2>越线概率的误差</h2>
        ${chip(both,z?.passed?"good":"")}</div>
      <div class="v-inner">
        <div class="v-facts">
          ${kpi("相对降损",pct(gain),interval(x.lo,x.hi),tone(gain))}
          ${kpi("改善的市场",x.wins+" / "+x.assets,"月份 "+x.month_wins+" / "+(s.g==="summer"?4:12))}
          ${kpi("实际越线",num(r.stats.events),num(r.n)+" 个市场小时")}
        </div>
        <div class="v-diff"><div><b>${refs[s.which]}</b><strong>${num(x.reference_brier,8)}</strong></div>
         ${ic("arrow",22)}<div><b>加末词 W</b><strong>${num(x.brier,8)}</strong></div></div>
        <p>同一批样本的 Brier，越小越好。括号内为周块 95% 配对区间。${sub}。</p>
      </div></section>`;
  }
  function decide(s){
    const {r,cut,credit}=s;
    const ratio=100*cut;
    const i0=r.t[0],w=Math.round((r.t.at(-1)-i0)/3600)+1;
    const n=new Float64Array(w),sums=new Float64Array(w);
    const part=s.lists={plus:[],lost:[],up:[],down:[]};
    const p=r["p__"+s.left],q=r["p__"+s.right];
    for(let i=0;i<r.n;i++){
      const a=+(p[i]>=ratio),b=+(q[i]>=ratio);
      const t=(r.t[i]-i0)/3600;
      n[t]++;
      if(a===b)continue;
      part[r.event[i]?(a?"plus":"lost"):(a?"up":"down")].push(i);
      sums[t]+=(a-b)*(credit*r.event[i]-1);
    }
    const {plus,lost,up,down}=part;
    const more=plus.length-lost.length;
    const extra=more+up.length-down.length;
    const net=credit*more-extra;
    const scaled=cut===20&&credit===5;
    const ci=scaled?[s.test.net_lo,s.test.net_hi]:Q.records.interval(sums,n);
    const savings=1000*net/r.n;
    const enough=ci&&(ci[0]>0||ci[1]<0);
    return `<div class="v-facts v-actions">
      ${kpi("额外核查",sign(extra,0),"误报 "+sign(up.length-down.length,0))}
      ${kpi("净增命中",sign(more,0),num(plus.length)+" 新增 · "+num(lost.length)+" 漏掉",tone(more))}
      ${kpi("模拟节省",sign(net,0),"核查单位",tone(net))}
    </div>
    <div class="v-equation">每次核查记 1。价值 ${credit} × 净命中 (${more}) − 额外核查 (${extra}) = <b>${net}</b></div>
    <p>${more>0&&extra>0?`每多抓一次，平均多查 <b>${num(extra/more,2)}</b> 次。`:""}每千个市场小时 ${sign(savings,3)}，95% 区间 ${ci?interval(...ci):"—"}。${enough?"":"差异未达显著。"}${scaled?"原方案，按周重抽。":"试算，浏览器按周重抽。"}按每次命中等额减损测算。</p>`
  }
  function controls(s){
    return `<section class="card v-action">
      <div class="cardtop"><h2>转化为风险提醒后的实际增益</h2>
      <span class="meta">模拟成本　·　全时段</span></div>
      <div class="v-inner"><div class="v-settings">
       <div><label for="v-cut">核查概率门槛</label><output id="v-line">${s.cut}%</output>
        <input type="range" min="1" max="80" value="${s.cut}" id="v-cut"></div>
       <label>每次及时命中抵几次核查 <select aria-label="单次命中价值" id="v-credit">${opts({1:"1 次",2:"2 次",3:"3 次",4:"4 次",5:"5 次",7:"7 次",10:"10 次",15:"15 次",20:"20 次",50:"50 次"},s.credit)}</select></label>
      </div><div id="v-bill">${decide(s)}</div></div></section>`;
  }
  function trace(s){
    const {r,lists}=s;
    const key=s.kind;
    const rows=lists[key];
    const prefix=s.form;
    const row=rows[s.index];
    const actual=row!==undefined;
    const nav=Object.entries(changes).map(([k,name])=>`<button data-act="v-list" data-id="${k}" aria-pressed="${key===k}">${name} <b>${num(lists[k].length)}</b></button>`).join("");
    const ticker=actual?`<div class="between wrap v-stamp">
      <div><b>${esc(r.assets[r.asset[row]])}</b> <span class="v-id">W${pad(r.w[row])}</span>　${stamp(r.t[row]).slice(0,16)}</div>
      <div class="row"><button class="btn icon" aria-label="上一条" data-act="v-step" data-id="-1" ${s.index?"":"disabled"}>${ic("prev",14)}</button>
       <span>${num(s.index+1)} / ${num(rows.length)}</span>
       <button class="btn icon" aria-label="下一条" data-act="v-step" data-id="1" ${s.index<rows.length-1?"":"disabled"}>${ic("next",14)}</button></div></div>`:"";
    const cell=(name,k)=>{
      const p=r["p__"+k][row]/10000;
      return `<div class="v-row ${k===s.left?"primary":k===s.right?"other":""}"><span>${name}</span>
       <span><i style="width:${p*100}%"></i><em style="left:${s.cut}%"></em></span><b>${pc(p,2)}</b><small>${p>=s.cut/100?"提醒":"暂缓"}</small></div>`;
    };
    const info=actual?`${ticker}<div class="v-rivals">
      ${cell("原组合",prefix)}${cell("加 W"+pad(r.w[row]),s.left)}
      ${["S","C","R"].map(k=>cell("加 "+k+pad(r[k.toLowerCase()][row]),prefix+"+LR"+k)).join("")}
    </div><p>前一小时波动为警戒线的 ${num(r.previous[row],3)} 倍。等五分钟，实测 <b>${num(r.y[row],3)} 倍</b>，${r.event[row]?"越线":"没有越线"}。${s.g==="summer"?"四个月共用 7 月编号。":"编号只在当月有效。"}</p>`:
    `<div class="v-none">按当前设置没有这类变动。</div>`;
    return `<div class="v-mode">${nav}</div>${info}`
  }
  function refresh(s){
    $("#v-example").innerHTML=trace(s);
  }
  function recalc(s){
    $("#v-line").textContent=s.cut+"%";
    $("#v-bill").innerHTML=decide(s);
    s.index=0;refresh(s);
    const z=new URL(location.href);
    z.hash=route(s,{cut:s.cut,credit:s.credit,case:s.kind});
    try{history.replaceState(null,"",z)}catch{}
  }
  function exportChanges(s){
    const {r}=s;
    const rows=[];
    for(const [k,items] of Object.entries(s.lists)){
      for(const i of items){
        rows.push([stamp(r.t[i],0),r.assets[r.asset[i]],r.w[i],s.cut,s.credit,changes[k],r["p__"+s.left][i]/1e4,r["p__"+s.right][i]/1e4,r.previous[i],r.y[i],r.event[i]].join(",")+"\r\n");
      }
    }
    Q.records.download("utc,asset,W,threshold_pct,value,change,"+s.left+","+s.right+",prior_ratio,realized_ratio,event",rows,"decisions-"+s.g+"-"+s.cut+".csv");
  }
  async function stack(s,valid){
    const opt=s.opt;
    s.form=opt.form==="without"||(!opt.form&&s.g==="summer")?"without":"cheap";
    s.which=Object.hasOwn(refs,opt.against)?opt.against:"base";
    s.left=s.form+"+LRW";
    s.right=s.form+(s.which==="base"?"":"+LR"+s.which);
    s.kind=Object.hasOwn(changes,opt.case)?opt.case:"plus";s.index=0;
    s.cut=vals(opt.cut,20,1,80);s.credit=[1,2,3,4,5,7,10,15,20,50].includes(+opt.credit)?+opt.credit:5;
    s.r=await Q.records.read("stack/"+s.g,["t","asset","event","high","previous","y","w","s","r","c",
      ...["","+LRW","+LRS","+LRR","+LRC"].map(p=>"p__"+s.form+p)]);
    if(!valid())return;
    s.picker={late:groups.late,first:groups.first,summer:"固定 7 月版　2026.08 – 11"};
    const folder=s.g==="summer"?"experiments/prior/stack/summer/":"experiments/prior/stack/fresh/";
    const body=top(s,"已有连续模型，再读一个词呢？","先用连续成交、历史波动预测，再加入一份多读末词的回归。每个整点对照随后一小时的真实波动。",
      doc(folder+"README.md","完整研究"));
    const frame=`<section class="card v-picker between wrap"><label>基础 <select aria-label="基础组合" id="v-form">${opts(control,s.form)}</select></label>
     <label>加末词 W　对比 <select aria-label="对照编码" id="v-ref">${opts(refs,s.which)}</select></label></section>
     <div class="v-grid">${effects(s)}${allocation(s)}
      ${controls(s)}<section class="card v-subject"><div class="cardtop"><h2>决策变化明细</h2>
       <button class="lnk" data-act="v-export">${ic("download",15)} 下载变动</button></div>
       <div class="v-inner" id="v-example">${trace(s)}</div></section>
     </div>
     <div class="v-tail"><span>${s.g==="summer"?"固定 7 月版，29 个市场，调权从八月开始。":"滚动样本外结果。"}每类按时间排序，默认第一条。单条概率向下保留至万分之一，整百分比阈值决定不变。全表统计用原精度。</span>
     ${doc(folder+"pairs.csv","查看全部配对")}</div>`;
    s.host.innerHTML=`<div class="sig v">${body+frame}</div>`;
    $("#v-ref").onchange=e=>changed(s,{against:e.target.value,cut:s.cut,credit:s.credit});
    $("#v-form").onchange=e=>changed(s,{form:e.target.value,cut:s.cut,credit:s.credit});
    $("#v-cut").oninput=e=>{s.cut=+e.target.value;recalc(s)};
    $("#v-credit").onchange=e=>{s.credit=+e.target.value;recalc(s)};
  }
  let active;
  action("v-export",()=>exportChanges(active));
  action("v-step",delta=>{active.index=clamp(active.index+Number(delta),0,active.lists[active.kind].length-1);refresh(active)});
  action("v-list",k=>{active.kind=k;active.index=0;refresh(active);try{history.replaceState(null,"",route(active,{case:k,cut:active.cut,credit:active.credit}))}catch{}});
  action("v-method",()=>popup("只让已经结算的成绩投票",`<div class="prose">
    <h3>每个备选怎样训练</h3><p>${active.g==="summer"?"整个 8–11 月只用 7 月版的网络和回归系数，收件市场用自己 4 月的历史确定单位。":"每月单独训练。"}连续模型 X 由 16 个训练市场拟合。HAR 与逻辑回归用前 1、6、24 小时的波动。末词版额外加上当时最后一个编号的分类截距。对照中 S 只学历史形态，C 直接数改价格与成交速度，R 专门给未来相对波动分档。</p>
    <h3>一天只改一次</h3><p>每天 UTC 0 时只拿此前已结算的预报，按最近 56 天的反馈校准各份概率。把过去每一天当时真正能得到的校准概率保留下来，再找一组总和为 1 的非负权重，降低历史的概率误差。开始时没有反馈，只读 X。各市场独立维护自身校准系数。</p>
    <p>扩展组合还加入只看强度、节奏、方向的 Transformer 和另一个读取相对波动编号的 Transformer。每个方案独立估权，所以加入末词也会改变其他模型的权重。</p>
    ${doc(active.g==="summer"?"experiments/prior/stack/summer/方案.md":"experiments/prior/stack/fresh/方案.md","评分前写下的五个比较")}</div>`));
  Q.value={top,opts,pct,interval,route,changed,kpi,vals,sections:{stack}};
  Q.views.value=async(opt,host,valid)=>{
    const data=await S.file("increment");if(!valid())return;
    const view=Object.hasOwn(Q.value.sections,opt.view)&&(opt.view!=="alphabet"||data.alphabet)?opt.view:"stack";
    const g=opt.g==="summer"&&["stack","alphabet"].includes(view)?"summer":opt.g==="first"?"first":opt.g==="blind"&&["reuse","seats"].includes(view)?"blind":"late";
    const s=active={g,view,opt,host,data};
    await Q.value.sections[view](s,valid);
    if(!valid())return;
    $("#v-group").onchange=e=>changed(s,{g:e.target.value,cut:s.cut,credit:s.credit,rate:s.rate,t:undefined});
  };
})();
