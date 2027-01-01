/* Keep original and recalibrated readings side by side. Only the hour endpoint is changed. */
(()=>{
  "use strict";
  const {S,$,ic,esc,stamp,md,hm,bp,num,pc,tip,chip,sign,link,doc,tone,range,action,segment,popup}=Q;
  const {kpi,interval}=Q.value;
  const names={word:"逐词续写 · W",base:"去词续写",direct:"直接预测 · W",raw:"连续成交",candle:"分钟特征"};
  const options=(d,k)=>Object.entries(d).map(([v,n])=>`<option value="${esc(v)}" ${String(k)===v?"selected":""}>${esc(n)}</option>`).join("");
  const path=(phase,opts={})=>link("live",{archived:"bands",phase,...opts});
  const query=opts=>{const {page,...args}=S.params();location.hash=link("live",{...args,...opts})};
  const valid=(v,map,d)=>Object.hasOwn(map,v)?v:d;
  const namesPhase={signed:"提前写下的区间",reread:"历史预报补算",miss:"384 条都没抓住"};
  const events={none_crossed:"没有一条越线，实际却越线",outside_all:"实测超过所有情景",restored_upper:"上界调整后覆盖",lost_upper:"上界调整后漏掉",restored_lower:"下界调整后覆盖",lost_lower:"下界调整后漏掉"};
  const markets={cohort:"2026 年 2–7 月 · 同期组",early:"2025 年 2–7 月 · 早一年"};
  const groups={all:"全部起报",normal:"之前未越线",active:"之前已经越线"};
  const pretty=x=>num(x,2);
  const bpRange=x=>pretty(x[0])+" – "+pretty(x[1]);
  const IS=(v,y)=>v[1]-v[0]+20*Math.max(0,y-v[1],v[0]-y);
  const headline=(phase,title,sub,tools)=>`<div class="page-head"><div><h1>${title}</h1><p>${sub}</p></div>
   <div class="row wrap"><a class="btn" href="#live">${ic("prev",14)} 实时服务</a><button class="lnk" data-act="band-how">如何校准 ${ic("info",14)}</button></div></div>
    <div class="between wrap sig-controls"><nav class="sig-tabs">${Object.entries(namesPhase).map(([id,v])=>`<a href="${path(id)}" ${phase===id?'aria-current="page"':""}>${v}</a>`).join("")}</nav><div class="row wrap">${tools}</div></div>`;
  function narrow(row,y,arm){
    const g=row.gate_bp,items=Object.keys(names);
    const far=Math.max(g,...items.flatMap(k=>[row[k].band[1],row[k].adj[1]]),y||0)*1.06;
    const bar=side=>`<span style="left:${100*side[0]/far}%;width:${100*(side[1]-side[0])/far}%"></span>`;
    return `<div class="scroll"><table class="bn-raw"><thead><tr>
       <th>预测方式</th><th>原区间 / bp</th><th>校准后 / bp</th><th>原值与校准</th>
       <th>越线概率</th><th>校准后</th>${y==null?"":"<th>区间得分变化</th>"}</tr></thead><tbody>
       ${items.map(k=>{
         const x=row[k],a=x.band,b=x.adj,d=y==null?0:(IS(a,y)-IS(b,y))/g;
         return `<tr class="${arm===k?"bn-selected":""}">
           <td>${names[k]}</td><td>${bpRange(a)}</td><td>${bpRange(b)}</td>
           <td class="bn-bars"><div>${bar(a)}${bar(b)}<i style="left:${100*g/far}%"></i>${y==null?"":`<b style="left:${100*y/far}%"></b>`}</div></td>
           <td>${pc(x.p,2)}</td><td>${pc(x.p_adj,2)}</td>${y==null?"":`<td class="${tone(d)}">${sign(d,3)}</td>`}</tr>`
       }).join("")}
     </tbody></table></div>
     <div class="bn-key"><span><i></i>原始 90%</span><span><i></i>校准后 90%</span><span><i></i>警戒线</span>${y==null?"":"<span><i></i>真实值</span><span>得分变化为原分数减校准分数，正值为改善。</span>"}</div>`;
  }
  Q.liveBands=(row,y)=>row?`<section class="bn-block"><div class="between wrap">
      <h3>目标小时的波动区间</h3><div class="row wrap"><button data-act="band-how" class="lnk">怎样计算 ${ic("info",13)}</button>
       <a class="lnk" href="${path("signed")}">其他时段 ${ic("next",14)}</a></div></div>
      ${narrow(row,y)}<p>在本轮预报中一并写入。固定参考期截止北京时间 ${stamp(row.cutoff).slice(0,16)}，只改小时终点，图中的路径仍是原模型生成的结果。</p></section>`:"";
  function yes(x,n){return pc(x/n,1)+" · "+num(x)}
  function scores(summary,arm,scope){
    if(!summary)return `<div class="card pad">这组预报还没取得结局。</div>`;
    const l=summary[arm],r=summary[arm+"_adj"],benefit=100*(1-r.score/l.score);
    return `<section class="card"><div class="cardtop wrap"><div class="row wrap"><h2>同一批真实行情</h2>
       <select aria-label="选择读者" id="bn-arm">${options(names,arm)}</select></div>
       ${segment([["hours","间隔一小时"],["all","所有轮次"],["visit","只看这轮"]],scope,"band-scope")}</div>
     <div class="bn-metrics v-facts">
       ${kpi("校准后区间降损",sign(benefit,2)+"%","越高越好",tone(benefit))}
       ${kpi("实测在带内",num(l.covered)+" → "+num(r.covered),"共 "+num(l.n)+" 个市场小时")}
       ${kpi("实测高于上界",num(l.above)+" → "+num(r.above),num(l.below)+" → "+num(r.below)+" 次低于下界")}
     </div><div class="scroll"><table class="bn-stats"><thead><tr><th>预测方式</th><th>区间分数 ↓</th><th>校准后 ↓</th><th>原覆盖</th><th>校准后</th><th>带宽变化</th><th>Brier ↓</th><th>校准后 ↓</th></tr></thead><tbody>
       ${Object.entries(names).map(([k,v])=>{
         const a=summary[k],b=summary[k+"_adj"];
         return `<tr class="${arm===k?"bn-selected":""}"><td><button class="lnk" data-act="band-arm" data-id="${k}">${v}</button></td><td>${num(a.score,4)}</td><td>${num(b.score,4)}</td><td>${pc(a.covered/a.n)}</td><td>${pc(b.covered/b.n)}</td><td>${sign(b.width-a.width,4)}</td><td>${num(a.brier,6)}</td><td>${num(b.brier,6)}</td></tr>`;
       }).join("")}
      </tbody></table></div>
      <div class="cardfoot"><span>实测越线 ${l.cross} 次。带宽和区间得分以各市场警戒线为单位。固定的 20% 提醒门槛不影响分数。</span></div></section>`;
  }
  async function audit(opt,host,validPage,phase){
    const recent=phase==="signed";
    const data=await S.file(recent?"bands":"posthoc");
    if(!validPage())return;
    const times=data.rounds.filter(x=>x.rows);
    if(!times.length){host.innerHTML='<p>暂无有效预报。</p>';return}
    const arm=valid(opt.arm,names,"word");
    const visit=times.find(r=>r.t===+opt.t)||times[0];
    const t=visit.t,closed=visit.status==="settled";
    const row=visit.rows.find(r=>r.asset===(opt.a||"BTC"))||visit.rows[0];
    const asset=row.asset;
    const scope=["all","visit"].includes(opt.scope)?opt.scope:"hours";
    const title=recent?"在开窗前，把上下界都写下来":"换一种读法，旧预报会变多少？";
    const nClosed=times.filter(r=>r.status==="settled").length;
    const line=recent?`共 ${times.length} 轮提前写下两组区间，已结算 ${nClosed} 轮${nClosed<times.length?"，其余 "+(times.length-nClosed)+" 轮保留原预报，未计分":""}。先留五分钟，再看下一小时的实现波动。`:"原模型当时已签发。以下基于更早的历史成交分位分布，对同一批已签发预报进行区间重校准对照。";
    const form=(arr,k)=>options(Object.fromEntries(arr),k);
    const optionsTime=form(times.map(r=>[r.t,md(r.t)+" · "+(r.rows[0].y_bp==null?"已记录":"已结算")]),t);
    const detail=recent?doc("src/language/deploy/calls/"+t+".json","报时回执")+doc("src/language/deploy/pred/"+t+".json","五套读数"):`<a class="lnk" href="${link("write",{t,a:asset,show:1})}">看原预测 ${ic("next",13)}</a>`;
    const select=`<select id="bn-time" aria-label="预报时间">${optionsTime}</select><select id="bn-market" aria-label="交易对">${form(visit.rows.map(x=>[x.asset,x.asset+" / USDT"]),asset)}</select>`;
    const overview=scope==="visit"?visit.stats:data[scope];
    host.innerHTML=`<div class="sig v bn">${headline(phase,title,line,select)}
       <div class="stack">
        <section class="card">
        <div class="cardtop wrap"><div class="row wrap"><h2>${asset}　${hm(t+300)} – ${hm(t+3900)}</h2>
          ${chip(recent?"提前记录":"历史重校准",recent?"good":"warn")}
        </div><div class="row wrap"><span class="meta">截点后 ${num(visit.delay/1000,1)} 秒写入${recent?"":"原版"}</span>${detail}</div></div>
        <div class="bn-metrics v-facts">
          ${kpi("过去一小时 / 线",num(row.previous,3)+" ×",row.previous>1?"已越线":"未越线")}
          ${kpi("目标小时波动",closed?bp(row.y_bp,2):"待结算","警戒线 "+bp(row.gate_bp,2))}
          ${kpi(names[arm],bpRange(row[arm].adj),"校准区间 · 基点")}
        </div>
        ${narrow(row,row.y_bp,arm)}
        </section>
        ${scores(overview,arm,scope)}
        <div class="cardfoot wrap"><span>${recent?`五轮中 ${times.length} 轮按时。先看 16:15、17:15，北京时间。相邻 15 分钟起报共用 45 分钟行情。`:"仅统计具备有效回执的轮次。相邻起报共用 55 分钟。"}跨期持续性验证见半年回放与多月汇总。</span>${doc(recent?"src/language/deploy/README.md":"src/language/reading/README.md","实验记录")}</div>
       </div></div>`;
    for(const [id,k] of [["arm","arm"],["time","t"],["market","a"]]){
      const el=$("#bn-"+id);if(el)el.onchange=()=>query({[k]:el.value})
    }
  }
  action("band-arm",arm=>query({arm}));
  action("band-scope",scope=>query({scope}));
  action("band-how",()=>popup("校准的是哪一对上下界",`<div class="prose">
     <h3>先冻结一张分位表</h3>
     <p>从十二月三日零点起，取截至十二月三十一日零点已结算的 671 个 UTC 整点。每个市场 671 次，共 10,736 条。对每种模型，统计实测在当时预报中的排名，按过去一小时是否越线分开。五套读者都得到用 15 秒收益判断的同一位状态，分钟特征组也一样。少见情形参考其他市场的排名分布。</p>
     <h3>只改区间的读法</h3>
     <p>原始中央 90% 区间取 5% 和 95% 分位。用表找到对应于实际 5%、95% 位置的模型分位。续写从已有的 384 个小时终点插值得到新边界。直接模型在保存的网格中读取。价格和模型参数都不变。</p>
     <h3>带子越宽越容易覆盖，怎样防止取巧？</h3>
     <p>区间分数等于带宽加 20 倍的带外距离，再除以本市场的警戒线。实测在带内时，只有带宽这一项。分数越低越好。网页的路径检查仍用原始逐点区间。历史研究按日更新，现场使用这一张固定的十二月参考表。</p>
     <div class="footer">${doc("src/language/reading/README.md","历史复算")}<a class="btn" href="${path("miss")}">看漏掉的冲击</a></div></div>`));

  function spectrum(z){
    const far=Math.max(z.y,1,z.paths.at(-1),z.ar_adj[1])*1.09;
    const pos=x=>100*x/far+"%";
    const bars=range(51).map(n=>0);
    for(const v of z.paths)bars[Math.min(50,Math.floor(v/far*51))]++;
    const h=Math.max(...bars);
    const box=x=>`<i style="left:${pos(x[0])};width:${pos(x[1]-x[0])}"></i>`;
    const marker=`<i class="bn-one" style="left:${pos(1)}"></i><i class="bn-event" style="left:${pos(z.y)}"></i>`;
    return `<div class="bn-hist">
      <div class="between"><strong>384 个终点</strong><span>实测 ${num(z.y,3)} 倍线</span></div>
      <div class="bn-freq">${bars.map((n,j)=>`<div style="height:${100*n/h}%" ${tip(num(j*far/51,3)+" – "+num((j+1)*far/51,3)+" 倍　"+n+" 条")}></div>`).join("")}${marker}</div>
      <div class="between bn-axis"><small>0</small><small>${num(far/2,2)} ×</small><small>${num(far,2)} ×</small></div>
      <div class="bn-strips">${box(z.ar)}${box(z.ar_adj)}${marker}</div>
      <div class="bn-key"><span><i></i>原区间</span><span><i></i>校准后</span><span><i></i>警戒线</span><span><i></i>真实</span></div></div>`;
  }
  function histTable(data){
    const measures=["ar","ar_adj","base","base_adj","direct","direct_adj"];
    const dic={ar:"续写 W",ar_adj:"校准后",base:"续写去词",base_adj:"校准后",direct:"小时直接",direct_adj:"校准后"};
    const m=data.interval["ar_adj/ar"];
    const n=data.interval["ar_adj/base_adj"];
    return `<section class="card">
      <div class="cardtop wrap"><h2>整段半年回放</h2><span class="meta">${num(data.n)} 个市场小时</span></div>
      <div class="v-inner"><div class="v-facts">
         ${kpi("续写区间降损",sign(m.gain,2)+"%",interval(m.lo,m.hi,2),tone(m.gain))}
         ${kpi("原始覆盖率",pc(data.methods.ar.cover),"目标 90%")}
         ${kpi("校准后覆盖率",pc(data.methods.ar_adj.cover),"每个整点的终点")}
      </div></div>
      <div class="scroll"><table class="bn-hist-table"><thead><tr><th>读者</th><th>带宽</th><th>带外惩罚</th><th>区间分数 ↓</th><th>越线 Brier ↓</th></tr></thead><tbody>
       ${measures.map((key,i)=>{
         const r=data.methods[key];
         return `<tr class="${i===1?"bn-selected":""}"><td>${i%2?"↳ ":""}${dic[key]}</td><td>${num(r.width,4)}</td><td>${num(r.low_cost+r.high_cost,4)}</td><td><b>${num(r.score,4)}</b></td><td>${num(r.brier,5)}</td></tr>`;
       }).join("")}</tbody></table></div>
      <div class="v-inner"><p>同样校准后，加词续写相对去词的区间降损 ${sign(n.gain,2)}%，七天配对区间 ${interval(n.lo,n.hi,2)}。每个市场用自己的警戒线作单位。每天只用已到期的过去 28 天预报更新校准表。概率单独考核。</p></div>
     </section>`;
  }
  async function missed(opt,host,ok){
    const d=await S.file("ranked");
    if(!ok())return;
    const sample=valid(opt.case,events,"none_crossed"),g=valid(opt.g,markets,"cohort");
    const group=valid(opt.regime,groups,"all"),set=d.summary[g],panel=set[group];
    const z=d.examples[g][sample],diag=set.diagnosis,r=diag.zero_but_event,peak=Math.max(...z.true_steps);
    const title="上界报低了，问题出在哪一步？";
    const text="用 384 个续写终点检查一次低估。再把后来发生的强度档交给原解码器，看看它最少会读出多少波动。";
    const tools=`<select id="bn-set" aria-label="历史面板">${options(markets,g)}</select>`;
    const q=diag.masked_381;
    host.innerHTML=`<div class="sig v bn">${headline("miss",title,text,tools)}
     <div class="v-grid">
       <section class="card">
        <div class="cardtop wrap"><h2>${esc(z.asset)} · ${md(z.t)}</h2>
         <select id="bn-case" aria-label="怎样选例">${options(events,sample)}</select></div>
        <div class="v-inner">
         ${spectrum(z)}
         <div class="v-facts">
          ${kpi("上小时 / 线",num(z.previous,3)+"×","起报时已知")}
          ${kpi("生成中最高",num(z.paths.at(-1),3)+"×",Q.sum(z.seed)+" 条越线")}
          ${kpi("真实 / 线",num(z.y,3)+"×",z.y>1?"实际越线":"没有越线")}
         </div>
         <div class="between wrap"><h3>真实强度档 I</h3><span class="meta">只在结算后读出</span></div>
         <div class="bn-steps">${z.true_i.map((v,i)=>`<div ${tip(hm(z.t+(i+2)*300)+"　I"+v+"　"+num(z.true_steps[i],3)+" 倍线")}><div><i style="height:${100*z.true_steps[i]/(peak||1)}%"></i></div><b>I${v}</b></div>`).join("")}</div>
         <div class="between bn-axis"><small>${hm(z.t+600)}</small><small>柱高是该段实现波动</small><small>${hm(z.t+3900)}</small></div>
         <p>将每段都按所属档中的最低值解码，合计仍有 <b>${num(z.true_i_range[0],3)} 倍线</b>。${z.true_i_range[0]>1?"这表明主要差异源自模型对极端状态路径的低概率估计。":"该下界低于警戒线，档内离散化幅度仍有进一步细分空间。"}上图的区间仅基于起报时可见的数据。样例取该类型在测试期首次出现的一条。</p>
        </div>
       </section>
       <div class="stack">
        <section class="card">
         <div class="cardtop"><h2>一条也没越线的时刻</h2><span class="meta">全部起报</span></div>
         <div class="v-inner">
           <div class="v-facts">
            ${kpi("实际越线",num(r.n),num(diag.no_hits)+" 个零命中样本")}
            ${kpi("之前在线下",num(r.quiet),"突发或重新升高")}
            ${kpi("最低解码也越线",num(r.above_even_at_min),"已知真实强度档")}
           </div>
           <p>三份模型各留一条。其余 381 条都平静时，实际越线次数是预留路径所估的 <b>${num(q.ratio,2)} 倍</b>，95% 区间 ${interval(q.ci[0],q.ci[1],2)}。增加抽样只能解决一部分低估。</p>
         </div>
        </section>
        <div class="between wrap bn-filter"><span>按起报前一小时的状态分组</span>${segment(Object.entries(groups),group,"bn-regime")}</div>
        ${histTable(panel)}
       </div>
     </div>
     <div class="cardfoot wrap"><span>两段跨年历史样本用于归因分解与稳定性检验，区间分数同时衡量覆盖紧度与尾部惩罚。</span>${doc("src/language/reading/README.md","复算和选例")}</div>
    </div>`;
    $("#bn-set").onchange=e=>query({g:e.target.value});
    $("#bn-case").onchange=e=>query({case:e.target.value});
  }
  action("bn-regime",regime=>query({regime}));
  Q.bandStudy=async(opt,host,ok)=>{
    const phase=valid(opt.phase,namesPhase,"signed");
    if(phase==="miss")return missed(opt,host,ok);
    return audit(opt,host,ok,phase);
  };
})();
