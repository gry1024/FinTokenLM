/* Local attribution of a 66-dimensional decision and one controlled perturbation.
   No outcome joins. All quantities come from one frozen forward pass. */
(()=>{
  "use strict";
  const {S,W,V,$,code,word,esc,num,sign,pc,range,md,hm,segment,action,popup,notify,tip,link,ic}=Q;
  const names={amplitude:"相对波动",count:"成交节奏",body:"净位移",flow:"主动净买",jump:"单跳集中"};
  const desc={
    amplitude:"未来的每五分钟均方根波动除以此前一小时的均方根波动。两端各加 0.1 个本地单位。",
    count:"未来每五分钟平均成交笔数除以此前一小时的平均笔数。两端各加 0.2 个本地单位。",
    body:"未来净对数收益，除以同期波动加 0.1 个本地波动单位。",
    flow:"未来主动净买额，除以总成交额加 0.1 个本地金额单位。",
    jump:"未来最大的单个 15 秒绝对收益，除以同期波动加 0.1 个本地波动单位。"
  };
  const periods=[5,15,60];
  let state;
  const vars=V.labels66.map((name,i)=>{
    const [,type,lead,v]=name.match(/^([a-z]+)(\d+)>(.+)$/);
    return {i,name,type,m:5*Number(lead),cut:Number(v)};
  });
  function parts(s,other){
    const {factor,centers,profiles}=s.probe.trace;
    const q=profiles[s.j];
    return vars.map(x=>{
      const i=x.i, p=q[i],a=centers[s.k][i],b=centers[other][i],weight=factor[i]**2;
      const margin=weight*((p-b)**2-(p-a)**2);
      return {...x,p,a,b,weight,margin};
    });
  }
  function sum(items){return items.reduce((z,v)=>z+v.margin,0);}
  const score=(s,k)=>Math.sqrt(s.probe.distances[s.j][k]);
  const signed=(x,n=2)=>sign(x,Math.abs(x)<.01?4:n);
  function prompt(s){
    const term=s.view==="all"?"影响最大的六项":names[s.view]+"的门槛";
    const rows=s.view==="all"?s.items.slice().sort((a,b)=>Math.abs(b.margin)-Math.abs(a.margin)).slice(0,6)
      :s.items.filter(x=>x.type===s.view);
    const best=s.items.slice().sort((a,b)=>b.margin-a.margin)[0];
    const byMetric=Object.keys(names).map(k=>({k,n:sum(s.items.filter(x=>x.type===k))}));
    const lead=byMetric.slice().sort((a,b)=>b.n-a.n)[0];
    const max=Math.max(.0001,...byMetric.map(x=>Math.abs(x.n)));
    const a=code(s.k),b=code(s.alt);
    const p=s.probe.arms.word.p;
    const buttons=byMetric.map(({k,n})=>{
      return `<button data-act="e-family" data-id="${k}" aria-pressed="${s.view===k}" ${tip(desc[k])}>
       <span>${names[k]}</span><b class="${n>=0?"":"minus"}">${signed(n)}</b>
       <span class="ex-weight"><i style="width:${100*Math.abs(n)/max}%" class="${n<0?"minus":""}"></i></span></button>`;
    }).join("");
    const cell=v=>`<td>${pc(v,2)}</td>`;
    return `<div class="between wrap ex-meta">
      <span>${esc(s.asset)}　·　${md(s.end-300)} – ${hm(s.end)}　·　原行情第 ${s.j+1} 格</span>
      <span class="row"><a href="pocket.html#${a}" target="_blank" rel="noopener" class="lnk">只拿 ${a} 能读出什么 ${ic("external",13)}</a><button class="lnk" data-act="e-download">${ic("download",14)}导出 66 项</button></span></div>
      <div class="ex-centers">
        <a href="${link("words",{id:s.k,a:s.asset,t:s.t})}"><span>距离最小　${num(score(s,s.k),3)}</span><strong>${word(s.k,24)}${W[s.k].title}</strong></a>
        <div><span>与第 ${s.order.indexOf(s.alt)+1} 名比较　${num(score(s,s.alt),3)}</span>
        <select aria-label="选择另一个词中心" id="e-other">${s.order.slice(1).map(k=>`<option value="${k}" ${k===s.alt?"selected":""}>${code(k)}　${W[k].title}　·　${num(score(s,k),2)}</option>`).join("")}</select></div>
      </div>
      <p class="ex-summary">只读截至 <b>${hm(s.end)}</b> 这一小时的成交，模型先估计 66 种后续事件。相比 <b>${b}</b>，<b>${a}</b> 的加权平方距离小了 <b>${num(sum(s.items),3)}</b>，其中<b>${names[lead.k]}</b>贡献最大。</p>
      <div class="ex-groups">${buttons}</div>
      <div class="between wrap ex-label"><b>${term}</b>
        <button class="lnk" data-act="e-family" data-id="all">${s.view==="all"?"按绝对贡献排序":"回到影响最大的六项"}</button></div>
        ${s.view==="all"?"":`<p>${desc[s.view]}</p>`}
      <div class="scroll"><table class="ex-row"><thead><tr><th>后续事件</th><th>这次估计</th><th>${a} 中心</th><th>${b} 中心</th><th>距离贡献</th></tr></thead>
      <tbody>${rows.map(v=>`<tr><td><span>${v.m} 分钟</span> ${names[v.type]} &gt; ${v.cut}</td>${cell(v.p)}${cell(v.a)}${cell(v.b)}
        <td class="${v.margin>=0?"ex-blue":"ex-brown"}" ${tip("平方距离权重 "+num(v.weight,3))}>${signed(v.margin,3)}</td></tr>`).join("")}</tbody></table></div>
      <p class="ex-fine">蓝色正数支持 ${a}，棕色负数支持 ${b}。点上面的类别查看每项。5 和 15 分钟从这格结束算，60 分钟另留 5 分钟准备。词中心是构词月的平均估计。</p>
      <div class="ex-rerun"><div><b>固定其余 287 格，只把 ${a} 换成 ${b}</b>
      <span>整段历史读到 ${md(s.t)}，比较之后一小时的直接风险概率。</span></div>
      <strong id="e-delta">${pc(p,2)}　→　计算中</strong></div>
      <p class="ex-fine">替换出的片段未必真实存在。它能反映这台模型有多依赖这枚词。要验证加词有没有用，需看<a class="lnk" href="#lab?tab=baseline&group=transfer">去词重训</a>。</p>`;
  }
  async function paint(s){
    const target=$("#e-root");if(!target)return;
    const alt=s.alt;
    s.items=parts(s,alt);target.innerHTML=prompt(s);
    $("#e-other").onchange=e=>{s.alt=Number(e.target.value);paint(s);};
    const cell=$("#e-delta");
    try{
      if(!s.swaps.has(alt))s.swaps.set(alt,S.run({t:s.t,tokens:s.probe.context},{arms:["word"],draws:0,override:[[s.j,alt]]}));
      const out=await s.swaps.get(alt);
      if(s!==state||!cell.isConnected||s.alt!==alt)return;
      const p=s.probe.arms.word.p, q=out.arms.word.p;
      cell.innerHTML=`${pc(p,2)} → ${pc(q,2)} <span>${signed((q-p)*100,3)} 个百分点</span>`;
    }catch(e){s.swaps.delete(alt);cell.textContent="未能重算";notify(e.message,true);}
  }
  action("e-family",k=>{state.view=state.view===k?"all":k;paint(state);});
  action("e-download",()=>{
    const {items,k,alt,asset,end}=state;
    Q.records.download("asset,word_end_utc,field,predicted,center_"+code(k)+",center_"+code(alt)+",weight,margin",
    items.map(x=>[asset,end,x.name,x.p,x.a,x.b,x.weight,x.margin].join(",")+"\r\n"),
    asset+"-"+end+"-"+code(k)+"-"+code(alt)+".csv");
  });
  Q.explain=async({asset,t,j,recorded,probe,valid})=>{
    const s=state={asset,t,j,end:t+(j-287)*300,view:"all",swaps:new Map()};
    const pop=popup("为什么写成 "+code(recorded)+"？",`<div id="e-root">${Q.loader("在浏览器计算这一次的条件概率")}</div>`,{class:"large ex-modal"});
    try{
      const run=await probe;
      if(!valid()||state!==s||!pop.open||!$("#e-root"))return;
      s.probe=run;s.order=range(32).sort((a,b)=>score(s,a)-score(s,b)); [s.k,s.alt]=s.order;
      if(s.k!==recorded)throw Error("本机重算的最近中心和原件不同，距离很近时请检查数值精度。");
      await paint(s);
    }catch(e){if($("#e-root"))$("#e-root").textContent=e.message;}
  };
})();
