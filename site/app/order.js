/* Preserve all 288 IPD rows, the latest W, and every count.
   Re-run the deployed reader on a local rearrangement. This is not a fitted forecast. */
(() => {
  "use strict";
  const {S,$,stamp,hm,sign,num,pc,word,ic,esc,chip,code,tone,notify,tip,action,doc,range}=Q;
  const {top,route,kpi,interval,sections}=Q.value;
  const names={cohort:"同期组　2025.08 – 2026.07",early:"早一年　2024.08 – 2025.07"};
  const labels={
    "last/ipd":"加末词","bag/last":"再加词频","slope/bag":"再加先后趋势",
    "slope/last":"词频和趋势一起加","slope/shuffle":"保留原顺序 对 乱序",
    "low_slope/low_bag":"只给波动档，趋势 对 词频",
    "order_next/order_bag":"背下相邻词 对 词频"
  };
  let active,held;
  function chart(s){
    const d=s.data.grammar[s.g];
    const a=d.pairs["slope/last"];
    return `<div class="cardtop"><h2>越线预测需要读多长？</h2><span class="meta">${num(d.n)} 条</span></div>
      <div class="v-inner">
       <div class="v-facts">
        ${kpi("只加末词",num(d.brier.last,6),"平均 Brier")}
        ${kpi("再给词频和趋势",num(d.brier.slope,6),"相同逻辑回归")}
        ${kpi("相对降损",sign(a.gain,3)+"%",interval(a.lo,a.hi,2),tone(a.gain))}
       </div>
       <div class="v-chartcap"><h3>先保留成交强弱及时间分布</h3><span>正值表示改善</span></div>
       <div class="scroll"><table class="v-prices v-order"><thead><tr><th>各自重训</th><th>降损 %</th><th>95% 区间</th></tr></thead><tbody>
        ${Object.entries(labels).map(([key,label],i)=>{
          const r=d.pairs[key];
          return (i===5?'<tr><th colspan="3" class="v-light">去掉强度、节奏、位移摘要与时间重心</th></tr>':"")+`<tr class="${i===3?"v-first":""}"><td>${label}</td><td class="${tone(r.gain)}"><b>${sign(r.gain,3)}</b></td><td>${interval(r.lo,r.hi,2)}</td></tr>`
        }).join("")}
       </tbody></table></div>
       <p>每个 W 都读过一小时，相邻两词有 55 分钟相同。先后趋势表示波动高的词在开头多还是结尾多。控制波动和成交的时间重心后，末词已捕获核心信息；进一步叠加词频与趋势的边际增益见上表置信区间。</p>
       <p>三项追加比较中，末词对无词的两批联合校正 p = ${num(s.data.grammar.joint["last/ipd"].holm,3)}。这些是另训的历史对照。左边用同一份已训练的 Transformer 只看敏感性。</p>
      </div>`;
  }
  function sentence(s,orig){
    const seq=orig?s.origin:s.change;
    return `<div class="og-sentence">
      ${seq.map((id,i)=>{
        const w=word(id,18);
        const more=`<small>${hm(s.p.t-(11-i)*300)}</small>`;
        return orig?`<div>${w}${more}</div>`:`<button class="${i===11?"pin":s.origin[i]===id?"":"moved"}" data-act="order-place" data-id="${i}" aria-label="第${i+1}格 ${code(id)}" aria-pressed="${s.selected===i}" ${i===11?"disabled":""}>${w}${more}</button>`
      }).join("")}
    </div>`;
  }
  function editor(s){
    const {p,result,origin,change,busy}=s;
    const count=origin.filter((id,i)=>change[i]!==id).length;
    const delta=100*(result-s.original);
    return `<div class="cardtop"><div class="row wrap"><h2>${esc(p.asset)} / USDT</h2><span class="meta">${stamp(p.t).slice(0,16)}</span></div>
       <button class="lnk" data-act="order-open">${ic("upload",15)}读行为文件</button></div>
      <div class="v-inner">
       <div class="between"><b>原始的十二个词</b><span class="meta">末词固定 ${code(origin[11])}</span></div>
       ${sentence(s,true)}
       <div class="between wrap"><b>试试另一种读法</b><div class="row"><button class="lnk" data-act="order-roll">${ic("swap",15)}乱序</button><button class="lnk" data-act="order-restore">还原</button></div></div>
       ${sentence(s,false)}
       <div class="og-status">${s.selected>=0?"选中了 "+code(change[s.selected])+"，再点另一格交换。":count+" 个位置的 W 改变。也可以依次点两格交换。"}　${busy?"正在重算…":"I、P、D 均未移动。"}</div>
       <div class="v-facts">
        ${kpi("按原顺序",s.original==null?"…":pc(s.original,3),"越线概率")}
        ${kpi("按新顺序",busy?"…":pc(result,3),"同一模型")}
        ${kpi("变了多少",busy?"…":sign(delta,3),"百分点")}
       </div>
       <p>浏览器运行三份模型，输入保持 288 组，仅调整末小时前 11 个 W 的位置。该交互操作用于检验模型对词序位置编码的敏感性响应（自由换序可能构造非典型序列组合）。</p>
       <div class="og-map-open"><button class="btn" data-act="og-map" ${s.original==null?"disabled":""}>${ic("squares",15)} 把 55 种交换都跑一遍</button><span>每次从原顺序出发</span></div>
      </div>`
  }
  function refresh(s){
    if(s.valid())$("#og-reader").innerHTML=editor(s);
  }
  async function run(s){
    const stamp=++s.run;
    const p=s.p,tail=s.change.slice();
    s.busy=true;refresh(s);
    if(s.original==null){
      const before=await S.run({t:p.t,tokens:p.tokens},{draws:0,arms:["word"]});
      if(!s.valid()||s.run!==stamp)return;
      s.original=before.arms.word.p;
    }
    const tokens=p.tokens.map((row,i)=>i<276?row:[...row.slice(0,3),tail[i-276]]);
    const after=await S.run({t:p.t,tokens},{draws:0,arms:["word"]});
    if(!s.valid()||s.run!==stamp)return;
    s.busy=false;
    s.result=after.arms.word.p;
    refresh(s);
  }
  function swapResult(s,i,j){
    const a=s.origin.slice();
    [a[i],a[j]]=[a[j],a[i]];
    return a;
  }
  action("og-map",async()=>{
    const s=active,p=s.p,before=s.original;
    const dialog=Q.popup("只换两个词，哪些位置影响最大？",`
      <div class="between wrap"><b>${esc(p.asset)}　${stamp(p.t).slice(0,16)}</b>
        <span class="meta">原始概率 ${pc(before,3)}</span></div>
      <p>前 11 个位置两两交换。每格是越线概率相对原始顺序的变化，单位为百分点。点一格，把交换放回读者。</p>
      <div class="scroll"><div class="og-matrix" id="og-heat"></div></div>
      <div class="between wrap og-foot"><span><i></i>更低 <i></i>更高　·　同词为 0</span>
      <button class="lnk" id="og-save" disabled data-act="og-save">导出 CSV ${ic("download",13)}</button></div>
      <p id="og-summary" aria-live="polite"></p>`,{class:"large"});
    const map=$("#og-heat"),summary=$("#og-summary");
    const from=i=>p.t-(11-i)*300;
    const label=i=>`<b>${code(s.origin[i])}<small>${hm(from(i))}</small></b>`;
    let cells="<span></span>"+range(10).map(i=>label(i+1)).join("");
    const list=[];
    for(let i=0;i<10;i++){
      cells+=label(i);
      for(let j=1;j<=10;j++){
        if(j<=i)cells+="<span></span>";
        else {
          const k=list.length;list.push({i,j});
          cells+=`<button id="og-b${k}" class="og-unit" data-act="og-swap" data-id="${i},${j}" disabled>…</button>`;
        }
      }
    }
    map.innerHTML=cells;
    const byKey={};
    for(const [k,x] of list.entries()){
      if(!s.valid()||!dialog.open||!map.isConnected||p!==s.p)return;
      const {i,j}=x;
      if(s.origin[i]===s.origin[j])x.p=before;
      else if(s.matrix)x.p=s.matrix[k].p;
      else {
        const tail=swapResult(s,i,j);
        const tokens=p.tokens.map((row,n)=>n<276?row:[...row.slice(0,3),tail[n-276]]);
        const result=await S.run({t:p.t,tokens},{draws:0,arms:["word"]});
        x.p=result.arms.word.p;
      }
      x.d=100*(x.p-before);
      const el=map.querySelector("#og-b"+k);
      el.textContent=x.d===0?"0":Math.abs(x.d)<.005?(x.d<0?"−ε":"+ε"):sign(x.d,2);
      el.disabled=false;
      const hint=hm(from(i))+" ↔ "+hm(from(j))+"　"+pc(x.p,3)+"（"+sign(x.d,3)+" 个百分点）";
      el.setAttribute("aria-label",hint);
      el.dataset.tip=hint;
      byKey[k]=el;
    }
    if(!s.valid()||p!==s.p)return;
    s.matrix=list;
    const d=Math.max(.001,...list.map(x=>Math.abs(x.d)));
    const peak=list.find(x=>Math.abs(x.d)===d);
    for(const [k,x] of list.entries()){
      const el=byKey[k];
      const rel=Math.abs(x.d)/d;
      if(x.d)el.style.background="rgba("+(x.d<0?"64,92,192":"209,96,47")+","+(0.08+0.84*rel)+")";
      if(rel>.65)el.style.color="#fff";
    }
    summary.textContent=(peak?"最大的一次交换 "+hm(from(peak.i))+" 和 "+hm(from(peak.j))+"，由 "+pc(before,3)+" 变到 "+pc(peak.p,3)+"。":"55 次的变化都小于 0.001 个百分点。")+"矩阵展示输入扰动的敏感性响应曲线，用于刻画各时间位置对输出概率的影响权重。ε 表示不足 0.005。";
    if(map.isConnected)$("#og-save").disabled=false;
  });
  action("og-swap",id=>{
    const [i,j]=id.split(",").map(Number),s=active;
    Q.close();s.change=swapResult(s,i,j);s.selected=-1;
    return run(s);
  });
  action("og-save",()=>{
    const s=active;
    const t=i=>s.p.t-(11-i)*300;
    if(!s.matrix)return;
    S.csv("order-"+s.p.asset+"-"+s.p.t+".csv",[
      ["time_a_utc","W_a","time_b_utc","W_b","p_original","p_after","delta_pp"],
      ...s.matrix.map(({i,j,p,d})=>[t(i),code(s.origin[i]),t(j),code(s.origin[j]),s.original,p,d])]);
  });
  function start(s,p){
    s.matrix=null;
    s.p=p;
    s.origin=p.tokens.slice(-12).map(x=>x[3]);
    s.change=[...s.origin.slice(0,-1).reverse(),s.origin[11]];
    s.original=null;s.selected=-1;
    return run(s);
  }
  action("order-place",id=>{
    const s=active,j=+id,i=s.selected;
    if(j===11)return;
    s.selected=i<0?j:-1;
    if(i===-1||i===j){refresh(s);return}
    [s.change[i],s.change[j]]=[s.change[j],s.change[i]];
    return run(s);
  });
  action("order-restore",()=>{active.change=active.origin.slice();active.selected=-1;return run(active)});
  action("order-roll",()=>{
    const s=active;
    for(let i=10;i>0;i--){
      const j=Math.floor((i+1)*Math.random());
      [s.change[i],s.change[j]]=[s.change[j],s.change[i]];
    }
    s.selected=-1;return run(s);
  });
  action("order-open",()=>$("#og-input").click());
  action("order-default",()=>{held=null;return start(active,builtin(active))});
  function builtin(s){
    return QPacket.unpack(Uint8Array.from(s.data.example.match(/../g),c=>parseInt(c,16)));
  }
  sections.grammar=async(s,valid)=>{
    s.picker=names;s.g=s.opt.g==="early"?"early":"cohort";
    const head=top(s,"只改词序，风险判断会变吗？","保留每种词出现的次数，固定最后一个词。下面先把前十一个词倒过来读。",doc("experiments/grammar/README.md","词序研究"));
    s.host.innerHTML=`<div class="sig v">${head}
     <div class="v-grid">
       <section class="card" id="og-reader"></section>
       <section class="card">${chart(s)}</section>
     </div>
     <div class="v-tail"><span>只读本机的 .qlm 文件，计算过程不上传行情。用固定版 9 月词典解码。</span>
      <div class="row"><button class="lnk" data-act="order-default">回到 ATOM</button>
       <a class="lnk" href="#codec">自己编码一份 ${ic("next",13)}</a></div>
     </div>
     <input type="file" id="og-input" accept=".qlm" hidden></div>`;
    active=s;s.valid=valid;s.run=0;
    $("#og-input").onchange=async e=>{
      try{
        const f=e.target.files[0];if(!f)return;
        const p=QPacket.unpack(await f.arrayBuffer());
        if(!s.valid())return;
        if(p.format!=="QLM1")throw Error("需要包含 W 的 .qlm 文件。");
        held=p;
        await start(s,p);
      }catch(err){notify(err.message)}
      finally{e.target.value=""}
    };
    await start(s,held||builtin(s));
  };
})();
