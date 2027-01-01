/* A signed forecast and its later observation. The training model is fixed.
 * Only the local workbench may inspect artificial edits or new random draws. */
(()=>{
  "use strict";
  const {D,S,W,$,$$,action,hm,md,stamp,ic,pad,esc,pc,num,bp,pp,sign,word,glyph,code,clamp,range,mean,sum,hues,prices,
         help,tip,popup,close,link,notify,loader,chip,segment,instruments,armHelp,path,aggregate}=Q;
  const keys=Object.keys(D.frames).map(Number).sort((a,b)=>a-b);
  const armList=["word","base","candle","raw","raw_word","soft","shape"];
  const directions=["大幅下行","明显下行","温和下行","几乎持平","温和上行","明显上行","大幅上行"];
  const lineage="严格评估某个词的增量需通过去词重训对照；单步替换用于评估模型对该词的响应敏感度。";
  let M,listener;
  function opened(v=M){return v&&v.valid()&&M===v;}
  const seq=()=>M.fresh||M.sealed;
  const changed=()=>M.edit!=null;
  const truth=()=>M.reveal&&M.sealed.actual?M.sealed.actual:null;
  const model=()=>M.fresh?(changed()?"换词推演":"本机重算"):"原始签发";
  function goto(t=M.t,a=M.a,more={}){
    const dest=link("write",{a,t,...more});
    if(location.hash===dest)Q.reload();else location.hash=dest;
  }
  function position(j,future=false){
    if(future)return hm(M.t+(j+1)*300);
    return hm(M.t+(j-287)*300);
  }
  const tokenTip=(row,label)=>`${label} · ${code(row[3])}  ${W[row[3]].title}\n强度 I${row[0]}   笔数 P${row[1]}   方向 D${row[2]}\n${directions[row[2]%7]}${row[2]>=7?"，带单跳":""}`;
  function token(row,j,part){
    const [i,p,d,k]=row,active=M.focus===j&&M.part===part;
    const stamp=position(j,part!=="past");
    const label=tokenTip(row,stamp);
    return `<button type="button" class="token ${hues(k)} ${part==="past"&&M.edit?.[0]===j?"altered":""}" aria-pressed="${active}" aria-label="${esc(label)}" data-code="${k}" data-act="tok" data-part="${part}" data-id="${j}" ${tip(label)}>
      ${glyph(k,30)}<b>${code(k)}</b><small>${Q.captions[k]}</small></button>`;
  }
  function lane(rows,part,start){
    return `<div class="tiles ${part}">${rows.map((r,j)=>token(r,j+start,part)).join("")}</div>`;
  }
  function header(){
    const {t,a,frame,mature,idx}=M;
    return `<div class="write-head">
      <div class="row writeselect">
        <button class="market-label" data-act="pick-market" aria-label="更换交易对，当前 ${a}">${a}<span>/ USDT</span>${ic("down",17)}</button>
        <span class="divide"></span>
        <div class="time-stepper">
          <button class="btn icon quiet small" data-act="nudge" data-id="-1" aria-label="上一轮" ${idx<=0?"disabled":""}>${ic("prev",16)}</button>
          <button class="time-caption" data-act="pick-time" aria-label="更换起报时间">${ic("calendar",16)}${md(t)}${ic("down",14)}</button>
          <button class="btn icon quiet small" data-act="nudge" data-id="1" aria-label="下一轮" ${idx>=keys.length-1?"disabled":""}>${ic("next",16)}</button>
        </div>
      </div>
      <div class="row write-actions">
        <button class="status-stamp" data-act="receipt" ${tip("起报前最后成交价 "+prices(frame.last[M.i])+" USDT。点此查看签发摘要。")}>${ic(M.fresh?"chip":"checknote",15)}
          ${M.fresh?model()+" · "+num(M.fresh.ms)+" ms":stamp(frame.ms/1000).slice(11)+" 已记录"}</button>
        <button class="btn" data-act="rerun" ${M.busy?"disabled":""}>${M.busy?'<i class="spin"></i>推理中':ic("start",15)+"运行模型"}</button>
        <button class="btn primary" data-act="truth" ${mature?"":"disabled"}>${ic(truth()?"hide":"eye",17)}${mature?(truth()?"收起实况":"揭晓行情"):"待结算"}</button>
      </div>
    </div>
    ${M.fresh?`<div class="rerun-line"><div class="row wrap">${chip(model(),changed()?"warn":"tint")}
    <span>${changed()?`${position(M.edit[0])} 的 ${code(M.sealed.context[M.edit[0]][3])} 改为 ${code(M.edit[1])}。直接读出的概率由 ${pc(M.sealed.p.word)} 变为 <b>${pc(M.fresh.p.word)}</b>，用于评估模型对该词的响应敏感度。`:`288 组输入，${M.fresh.fullSeq.length} 次续写，浏览器用时 <b>${num(M.fresh.ms)} ms</b>。${M.fresh.replay?"已按原抽样顺序重跑。":"已更换随机数。"}`}</span></div>
    <div class="row"><button class="lnk" data-act="timings">查看计算</button><button class="btn small" data-act="original">${ic("replay",13)}返回原预报</button></div></div>`:""}`;
  }
  function sentence(){
    const {t,branch,part,sealed}=M,v=seq(),actual=truth();
    const after=v.branches[branch],past=sequences();
    return `<div class="language-head">
      <div class="row"><h2>成交行为</h2><span class="meta">${hm(t-3600)} – ${hm(t)}</span>${help("每格是五分钟。I、P、D 描述这一格，W 还读此前一小时的成交细节。条纹表示该词在七个未来事件上的相对概率排名。点击词可查阅。")}</div>
      <button class="lnk" data-act="day">全部 288 组 ${ic("next",14)}</button>
    </div>
    ${lane(past.slice(-12),"past",276)}
    <div class="language-head after">
      <div class="row"><h2>逐词续写</h2><span class="meta">${hm(t+300)} – ${hm(t+3900)}</span>
        <button class="buffer" data-act="tok" data-id="0" data-part="next" aria-pressed="${part==="next"&&M.focus===0}" ${tip("先生成 "+hm(t)+" 到 "+hm(t+300)+" 的 "+code(after[0][3])+"，留出五分钟传输和计算。之后 12 个词才计入预报。")}>5 分钟缓冲 ${ic("info",12)}</button></div>
      <div class="branch-picker">
        <button data-act="branch-prev" aria-label="上一条路径">${ic("prev",15)}</button>
        <button data-act="branches" aria-label="选择路径" ${tip("封存 384 条小时汇总，每个种子保留前 8 条逐步记录。点击切换。")}>抽看 ${pad(branch+1)}<span>/ ${v.branches.length}</span></button>
        <button data-act="branch-next" aria-label="下一条路径">${ic("next",15)}</button>
      </div></div>
      ${lane(after.slice(1),"next",1)}
      ${actual?`<div class="language-head actual-top"><div class="row"><h2>真实成交</h2><span class="meta">按同一本词典编码</span></div><span class="meta">结算后载入</span></div>${lane(actual.seq.slice(1),"actual",1)}`:""}
      <div class="inspect" id="inspector">${inspector()}</div>`;
  }
  function sequences(){
    if(!M.edit)return M.sealed.context;
    const history=M.sealed.context.slice();
    const [j,w]=M.edit;history[j]=[...history[j].slice(0,3),w];return history;
  }
  function selection(){
    const {part,focus:j,t,branch,sealed,u,units}=M,v=seq();
    const past=part==="past",real=part==="actual",buf=!past&&j===0;
    const row=past?sequences()[j]:real?sealedActual()[j]:v.branches[branch][j];

    let scale=[];
    if(past)scale=sealed.state[j];
    else if(real&&j>0)scale=[sealed.actual.rv[j-1]/u,sealed.actual.returns[j-1]/u,sealed.actual.count[j-1]/units[2]];
    else if(!real)scale=v.values[branch][j];
    const words=(past?"历史":real?"实况":buf?"缓冲":"续写");
    const end=past?t+(j-287)*300:t+300*(j+1);
    return {past,real,buf,j,row,k:row[3],w:W[row[3]],end,what:words,
      vol:scale[0]*u,net:scale[1]*u,n:scale[2]*units[2],scale};
  }
  const sealedActual=()=>truth()?.seq;
  function inspector(){
    const {past,real,j,row,k,w,end,what,vol,net,n}=selection();
    return `<div class="inspect-main"><div class="row wrap"><span class="inspect-tag">${what} · ${hm(end)}</span>
      <button data-act="inspect" class="word-title ${hues(k)}" aria-label="解读 ${code(k)} ${w.title}">${code(k)}<strong>${w.title}</strong>${ic("next",14)}</button></div>
      <div class="inspect-details"><span>${help("以下三项对应选中格。词名对应训练期典型行为形态。")} 强度 <b>I${row[0]}</b> · ${bp(vol)}</span><span>节奏 <b>P${row[1]}</b> · ${num(n)} 笔</span>
        <span>方向 <b>D${row[2]}</b> · ${sign(net)} bp</span></div></div>
      <div class="row inspect-actions">${past?`<button class="btn small" data-act="w-why">为何分到 ${code(M.sealed.context[j][3])}</button><button class="btn small" data-act="change" ${M.busy?"disabled":""}>${ic("swap",14)}换词</button>`:`<button class="btn small" data-act="inspect">${ic("stats",14)}词频</button>`}
      <a class="btn small quiet icon" aria-label="打开词典" href="${link("words",{id:k,t:M.t,a:M.a})}" ${tip("查看词典和训练样本")}>${ic("book",16)}</a></div>`;
  }
  function chartHeader(){
    return `<div>
    <div class="row"><h2>未来一小时</h2>${help("逐词生成 13 步。第 1 步是缓冲，第 2 到 13 步还原为五分钟波动和收益。各条路径从 "+hm(M.t+300)+" 重新归零。")}</div>
    <div class="legend">
      <button data-act="check-envelopes" class="lnk ev-open" ${tip("各时点分别取分位。点击对比终点和整条路径的实际覆盖率。")}><i class="swatch band"></i>逐点 90% 与 50% ${ic("next",11)}</button>
      <span><i class="swatch mid"></i>中位数</span><span><i class="swatch line"></i>路径 ${pad(M.branch+1)}</span>
      ${truth()?'<span><i class="swatch truth"></i>实际</span><span class="ev-warning"><i></i>带外</span>':""}
    </div></div>
    ${segment([["vol","累计波动"],["price","累计收益"]],M.mode,"chart-mode")}`;
  }
  action("check-envelopes",()=>Q.coverage(M.t,M.i,M.mode));
  function chartFoot(){
    const mode=M.mode,v=seq(),isVol=mode==="vol",z=v["word_ar_"+mode+"_q"][11],p=path(v.values[M.branch],M.u,mode)[12];
    const value=isVol?M.answer?.rv[M.i]:M.answer?.net[M.i];
    return `<div class="row wrap"><span>续写 384 条，${isVol?"越线":"上涨"}比例 <b>${pc(isVol?v.ar:v.up)}</b></span>
      <span class="divide"></span><span>中位数 <b>${bp(z[3]*M.u)}</b></span>${truth()?`<span class="divide"></span><span class="pos">实际 <b>${bp(value)}</b></span>`:""}</div><button class="lnk" data-act="distribution">查看分布 ${ic("next",13)}</button>`;
  }
  function drawChart(){
    const el=$("#fan");if(!el)return;
    Q.drawPaths(el,{mode:M.mode,t:M.t,u:M.u,gate:M.gate,seq:seq(),truth:truth(),branch:M.branch,showAll:M.overlay,
      focus:M.part==="past"?null:M.focus,
      select:j=>select(M.part==="actual"&&truth()&&j?"actual":"next",j)});
  }
  function renderPlot(){
    $("#plot-title").innerHTML=chartHeader();$("#plot-foot").innerHTML=chartFoot();drawChart();
  }
  function renderLang(){
    $("#language").innerHTML=sentence();
  }
  function select(part,j){
    M.focus=j;M.part=part;
    if(part!=="past")M.lastAhead=j;
    for(const el of $$("#language [data-act='tok']"))el.setAttribute("aria-pressed",String(el.dataset.part===part&&+el.dataset.id===j));
    $("#inspector").innerHTML=inspector();drawChart();
  }
  function decide(v,x){return v*100>=x?"核查":"暂缓";}
  function decisionLabel(p,truth,cut=Q.settings.cut){
    const call=p>=cut/100;
    if(truth==null)return call?"核查":"暂缓";
    return truth?(call?"命中":"漏报"):(call?"误报":"未触发");
  }
  function effect(a,b,y,cut=Q.settings.cut){
    const s=decide(a,cut),q=decide(b,cut);
    if(s===q)return y==null?"两版都建议"+s:`两版都${decisionLabel(a,y,cut)}`;
    if(y==null)return s==="核查"?"加词后触发提醒":"加词后取消提醒";
    if(y)return s==="核查"?"加词多捕捉一次越线":"加词漏掉一次越线";
    return s==="核查"?"加词多报了一次":"加词减少一次误报";
  }
  function numprob(p){return `${num(100*p,1)}<span>%</span>`;}
  function riskMeter(){
    const v=seq(),p=v.p.word,ref=v.p.base,cut=Q.settings.cut,isAlert=p*100>=cut;
    const {answer,i,gate}=M,actual=answer?.rv[i],y=truth()?actual>gate:null;
    const arms=["word","base","candle","raw","raw_word"];
    const max=Math.max(cut+1,...arms.map(k=>100*v.p[k]));
    const maxLine=Math.min(100,Math.max(30,Math.ceil((max+0.1)/10)*10));
    const x=k=>Math.min(100,Math.max(0,100*k/maxLine));
    return `<div class="decision-block">
      <div class="between"><h2>直接预测 · 波动越线 ${help("小时预测头从完整 24 小时序列直接给出波动分布。W 是其中一项输入。此处概率与左侧自由续写得到的比例分别验收。")}</h2><button class="icon-info lnk" data-act="methods">怎么读</button></div>
      <div class="target-time">${hm(M.t+300)} – ${hm(M.t+3900)}　实际波动 &gt; ${bp(gate,2)}</div>
      <div class="forecast-value"><strong>${numprob(p)}</strong>${chip(isAlert?"建议核查":"暂缓核查",isAlert?"warn":"good")}</div>
      <div class="diff-caption">加入行为词后${Math.abs(p-ref)<.0005?"基本不变":p<ref?"降低":"提高"} <b>${Math.abs(p-ref)<.0005?"":num(Math.abs(p-ref)*100,1)+" 个百分点"}</b></div>
      <div class="risk-lines">
        ${arms.map((k,j)=>`<button class="risk-row ${k==="word"?"main":""}" data-act="methods" data-id="${k}" ${tip(armHelp[k])}>
        <span>${k==="word"?"加词 W":k==="raw_word"?"连续 + W":instruments[k]}</span>
        <i class="track"><span style="width:${x(v.p[k]*100)}%"></span><em style="left:${x(cut)}%"></em></i>
        <strong>${pc(v.p[k])}</strong></button>`).join("")}
      </div>
      <div class="between cut-title"><label for="alarm-level">按直接概率提醒 ${help("概率达到门槛就核查。假设命中能避免相当于 5 次核查的损失，门槛取 20%。能避免 10 次则取 10%。按业务成本比设定。")}</label><div class="row">
      ${[10,20].map(k=>`<button class="shortcut" data-act="alarm" data-id="${k}" aria-pressed="${k===cut}">${k}%</button>`).join("")}
      <output for="alarm-level">${cut}%</output></div></div>
      <input id="alarm-level" type="range" aria-label="核查概率门槛" min="1" max="60" step="1" value="${cut}">
      <div class="meter-outcome ${y===null?"":p-ref===0||(decide(p,cut)===decide(ref,cut))?"same":(p>ref)===y?"better":"worse"}">
        <div class="row">${ic(y===null?"bell":"checknote",16)}<b>${effect(p,ref,y,cut)}</b></div>
        <p>${y===null?(isAlert!==(v.ar*100>=cut)?"续写越线占 "+pc(v.ar)+"，按它会"+(isAlert?"暂缓":"提醒")+"。这里按直接概率 "+pc(p)+" 判断。":"两版独立训练。"+(M.mature?"揭晓后可对照这一次的取舍。":"这一小时还没有结算。")):`实测 <strong>${bp(actual,2)}</strong>，${y?"超过":"没有超过"}波动线。${changed()?"本机换词用于评估模型敏感度。":"下方可查全部记录。"}`}</p>
      </div>
    </div>
    <div class="risk-footer">
      <a href="${link("audit",{a:M.a,t:M.t,cut})}" class="row between">查这一条的签发与结算 ${ic("arrow",16)}</a>
      <a href="#signal" class="row between">只发 5 位能读出什么 ${ic("arrow",16)}</a>
      <a href="#lab" class="row between">把词去掉，重训后怎样 ${ic("arrow",16)}</a>
      <a href="#value" class="row between">已有连续模型，再加一个词呢 ${ic("arrow",16)}</a>
    </div>`;
  }
  function renderRisk(keep=false){
    const node=$("#risk");if(!node)return;
    const prev=keep?$("#alarm-level"):null;
    if(!prev){node.innerHTML=riskMeter();return;}
    const tmp=document.createElement("div");tmp.innerHTML=riskMeter();
    for(const sel of [".forecast-value",".risk-lines",".cut-title",".meter-outcome",".risk-footer"]){
      $(sel,node).replaceWith($(sel,tmp));
    }
  }
  function also(){
    const {a,t,i,gate,frame,mature,answer}=M;
    const cut=Q.settings.cut,all=D.assets.map((s,k)=>[s,k,frame.p.word[k],frame.p.base[k]]);
    const ranked=all.sort((a,b)=>b[2]-a[2]);
    const updates=ranked.filter(([,k,p,q])=>decide(p,cut)!==decide(q,cut));
    return `<section class="card also">
      <div class="cardtop">
        <div class="row wrap"><h2>同一轮的 16 个市场</h2><span class="meta">原始签发 · ${updates.length} 个决定不同</span></div>
        <div class="row"><button data-act="market-csv" class="lnk">${ic("download",14)}下载本轮</button></div>
      </div>
      <div class="scroll"><table><thead><tr>
        <th>交易对</th><th>末词</th><th>加词</th><th>去词</th><th>分钟 K 线</th><th>连续成交</th><th>逐词续写</th><th>决定变化</th>${truth()?"<th>实测 / 波动线</th><th>加词版</th>":""}
      </tr></thead><tbody>
      ${ranked.map(([name,k,p,q])=>{
        const y=truth()?answer.rv[k]/D.units[k][0]/D.gate:null,diff=decide(p,cut)!==decide(q,cut);
        return `<tr class="${k===i?"active":""}"><td><a class="table-link" href="${link("write",{a:name,t,show:truth()?1:null})}">${name} ${ic("next",13)}</a></td>
          <td><a href="${link("words",{id:frame.tail[k],t,a:name})}" ${tip(W[frame.tail[k]].title)}>${word(frame.tail[k],18)}</a></td>
          <td><b>${pc(p)}</b></td><td>${pc(q)}</td><td>${pc(frame.p.candle[k])}</td><td>${pc(frame.p.raw[k])}</td><td>${pc(frame.ar[k])}</td>
          <td>${diff?chip(decide(q,cut)+" → "+decide(p,cut),"tint"):`<span class="muted">均${decide(p,cut)}</span>`}</td>
          ${truth()?`<td class="${y>1?"neg":""}">${num(y,2)} ×</td><td>${chip(decisionLabel(p,y>1),p>=cut/100===(y>1)?"good":"warn")}</td>`:""}</tr>`;
      }).join("")}</tbody></table></div>
      <div class="cardfoot"><span>整点是主要核验单位。每五分钟更新的两个相邻预报有 55 分钟重合。</span><a class="lnk" href="#audit">查看所有时点 ${ic("arrow",14)}</a></div>
    </section>`;
  }
  function paint(){
    const host=M.host;

    listener?.();
    host.innerHTML=`<section class="write" aria-label="市场行为续写">
      <div id="write-head">${header()}</div>
      <div class="board">
        <div class="card sequence">
          <section class="language" id="language">${sentence()}</section>
          <section class="paths">
            <div class="plot-title" id="plot-title">${chartHeader()}</div>
            <div id="fan" class="fan"></div>
            <div class="plot-foot" id="plot-foot">${chartFoot()}</div>
          </section>
        </div>
        <aside class="card risk" id="risk" aria-label="一小时波动的直接预测">${riskMeter()}</aside>
      </div>
      <div class="under-board"><span>${ic("info",14)}${M.t===D.featured&&M.a==="ATOM"?`这一例按两版概率分歧选定，选择时尚未结算。<button class="lnk" data-act="why-case">选例记录</button>`:"一组代表五分钟，输入共 288 组。词名对应训练期典型行为形态。"}</span>
      <div class="row"><a class="lnk" href="${link("words",{tab:"search",q:sequences().slice(-3).map(r=>r[3]).join("."),a:M.a,t:M.t})}">${ic("search",14)}查末三词</a><span class="divide"></span><a class="lnk" href="${link("codec",{a:M.a,t:M.t})}">${ic("chip",14)}编码为 748 B</a><span class="divide"></span><button class="lnk" data-act="receipt">${ic("receipt",14)}签发记录</button><span class="divide"></span><button class="lnk" data-act="export-sequence">导出序列 ${ic("download",14)}</button></div></div>
      <div id="also">${also()}</div>
    </section>`;
    listener=Q.watch($("#fan"),drawChart);
  }
  function next(step){
    M.branch=(M.branch+step+seq().branches.length)%seq().branches.length;
    renderLang();renderPlot();
  }
  function updateCut(cut,slider=false){
    Q.settings.cut=clamp(+cut,1,60);
    renderRisk(slider);
    $("#also").innerHTML=also();
  }
  action("alarm",id=>updateCut(+id));
  document.addEventListener("input",e=>{if(e.target.id==="alarm-level"&&opened())updateCut(e.target.value,true);});
  action("tok",(id,e)=>select(e.dataset.part,+id));
  action("chart-mode",id=>{M.mode=id;renderPlot();});
  action("branch-next",()=>next(1));action("branch-prev",()=>next(-1));
  action("truth",()=>{if(!M.mature)return;M.reveal=!M.reveal;if(M.part==="actual")M.part="next";paint();});
  action("nudge",id=>{const t=keys[M.idx+(+id)];if(t)goto(t);});
  action("original",()=>{M.fresh=null;M.edit=null;M.branch=0;paint();});
  action("pick-market",()=>{
    Q.pick("选择市场",D.assets.map((a,i)=>({
      html:word(M.frame.tail[i],20)+`<b>${a}</b> / USDT <span>越线概率 ${pc(M.frame.p.word[i])}</span>`,
      text:a+" USDT "+code(M.frame.tail[i]),select:()=>goto(M.t,a)
    })),"按交易对或末词搜索");
  });
  action("pick-time",()=>{
    Q.pick("起报时间 · 北京时间",keys.slice().reverse().map(t=>({
      html:ic("clock",15)+`${stamp(t).slice(0,16)} ${t%3600===0?chip("整点","tint"):""}<span>${D.answer[t]?"已结算":"待结算"}</span>`,
      text:stamp(t)+" "+md(t)+(t%3600?"":" 整点"),select:()=>goto(t)
    })),"输入时分、日期或「整点」");
  });
  action("why-case",()=>popup("这次是怎么选的",`<p>12 月 31 日 21:31，ATOM 当轮还要约四分钟才结算。取 20:30 这一轮，选出两版直接概率分歧最大的交易对，采用既定 20% 提醒门槛。保留这一案例，用于直观展示不同表征如何影响同一时刻的风险判断。</p><p>完整前瞻评估与跨月统计结果请前往前瞻核验与对照实验查看。</p><div class="footer">${Q.doc("docs/演示样本.md","读当时的选择记录")}<a href="#audit" class="btn primary">看全部</a></div>`));
  action("methods",id=>popup("同一小时，两种读法",`<div class="prose">
    <h3>直接估计一小时风险</h3><p>模型读完 288 组输入，用最后一个隐藏状态估计一小时的波动分布。下表的每一行都独立训练，同样的两层 Transformer，同样的三个种子。预报值是三者概率的平均。</p>
    <div class="method-table">${armList.map(k=>`<div class="${id===k?"selected":""}"><b>${instruments[k]}</b><span>${armHelp[k]}</span><strong>${pc(seq().p[k])}</strong></div>`).join("")}</div>
    ${Q.blendReadout(seq().p)}
    <h3>续写到一小时以后</h3><p>从下一组强度 I 开始，分别生成节奏 P、方向 D 和行为词 W，再带上这组符号继续。三个种子各写 128 条。第一步缓冲，接下来的 12 步还原收益与波动。末端越线的有 <b>${Math.round(seq().ar*384)} / 384</b> 条。续写比例有采样误差，和直接概率分开考核。</p>
    <h3>要不要提醒</h3><p>提醒线决定是否采取行动。当前 ${Q.settings.cut}%，波动线固定为 ${bp(M.gate,2)}。改动提醒线不会改变预测或实际越线标签。</p>
    <div class="footer"><a class="lnk" href="#lab">对照整个样本 ${ic("arrow",15)}</a></div></div>`));
  action("receipt",()=>{
    const {frame,t,answer,a,i}=M;
    popup("原始预报的时间记录",`<div class="prose">
      <div class="receipt-list">${[
        ["行情截止",stamp(t)],["签发记录",stamp(frame.ms/1000)+"."+String(frame.ms%1000).padStart(3,"0")],
        ["距开窗",num(t+300-frame.ms/1000,2)+" 秒"],["核验区间",md(t+300)+" – "+md(t+3900)],
        ["实际取回",answer?stamp(answer.asof/1000):"待结算"],[a+" / USDT 收盘",prices(frame.last[i])],["W 原始概率",pc(frame.p.word[i],4)]
      ].map(([k,z])=>`<div><span>${k}</span><b>${z}</b></div>`).join("")}</div>
      <h3>原始预测文件的 SHA-256</h3><code>${frame.hash}</code>
      <h3>训练与前瞻方案版本</h3><code>${D.sha}</code>
      <p>交易所报时与本机顺序日志协同记录签发先后与文件哈希，支持完整过程回溯。</p>
      <div class="footer">${Q.doc("docs/续写前瞻.md","查看方案")}<a class="btn primary" href="${link("audit",{t,a})}">核对这条记录</a></div></div>`);
  });
  action("inspect",()=>{
    const {j,past,real,k,w,what,row,end,n,vol,net}=selection();
    const v=seq();
    const same=!past&&v.word_ar_words[j].map((p,i)=>({p,i})).sort((a,b)=>b.p-a.p);
    const often=!past?Math.round(384*v.word_ar_words[j][k]):null;
    popup(what+" · "+hm(end-300)+" 至 "+hm(end),`<div class="prose">
      <div class="row">${word(k,31)}<h2>${w.title}</h2></div><p>${w.summary}</p>
      <div class="receipt-list">
        <div><span>强度 I${row[0]}</span><b>实现波动 ${bp(vol,2)}</b></div>
        <div><span>节奏 P${row[1]}</span><b>${past||real?"成交":"解码约"} ${num(n)} 笔</b></div>
        <div><span>方向 D${row[2]}</span><b>${directions[row[2]%7]}${row[2]>=7?"，有大单跳":""} · ${sign(net,2)} bp</b></div>
        <div><span>五位词 ${code(k)}</span><b>${k.toString(2).padStart(5,"0")}</b></div>
      </div>
      ${past?`<h3>它怎样得到这个名字</h3><p>先用 9 月市场学出 66 项概率，再把相近的预测归到 32 个中心。词名对应训练期聚类的典型行为形态，训练期共出现 ${num(w.prob.sep.n)} 次。</p>`:
      `<h3>同一步的候选词</h3><p>在 384 条续写的第 ${j+1} 步（含缓冲）有 ${often} 次出现 ${code(k)}。这里统计这一格的占比，前面的词各路径可以不同。</p>
      <div class="pick-list">${same.filter(a=>a.p>0).slice(0,6).map(({p,i})=>`<a href="${link("words",{id:i,t:M.t,a:M.a})}">${word(i,20)}<b>${W[i].title}</b><span>${pc(p)}</span></a>`).join("")}</div>`}
      <div class="footer">${past?'<button data-act="w-why" class="btn">看分词过程</button><button data-act="change" class="btn">换词</button>':""}<a class="btn primary" href="${link("words",{id:k,t:M.t,a:M.a})}">查看训练样本</a></div>
    </div>`);
  });
  action("day",()=>{
    const list=sequences();
    popup("过去 24 小时 · "+M.a,`<p>每行一小时。点任意一格可查看原始强度、笔数与方向，或者试着单独替换 W。</p>
    <div class="day-matrix">${range(24).reverse().map(h=>{
      const j=h*12;
      return `<div class="day-row"><span>${hm(M.t-(23-h)*3600)}</span>${list.slice(j,j+12).map((r,m)=>`<button class="${hues(r[3])}" aria-label="${esc(tokenTip(r,position(j+m)))}" title="${esc(tokenTip(r,position(j+m)))}" data-act="day-tok" data-id="${j+m}">${glyph(r[3],24)}<span>${pad(r[3])}</span></button>`).join("")}</div>`;
    }).join("")}</div>`,{class:"large"});
  });
  action("day-tok",j=>{close();select("past",+j);Q.actions.inspect();});
  action("branches",()=>{
    const v=seq();
    popup("选择一条真实抽样的续写",`<p>每个种子展示前 8 条。选择只影响词序和虚线。中位数与概率使用全部 384 条，粗略比较路径时可以看末端波动。</p>
      <div class="branch-list">${v.values.map((r,j)=>{
        const rv=path(r,M.u,"vol")[12],net=path(r,M.u,"price")[12];
        return `<button class="branch-choice ${j===M.branch?"chosen":""}" data-act="branch" data-id="${j}">
          <strong>${pad(j+1)}</strong><span class="trail">${v.branches[j].slice(1).map(g=>`<i class="${hues(g[3])}">${pad(g[3])}</i>`).join("")}</span>
          <span class="right ${rv>M.gate?"neg":""}">波动 ${bp(rv)}</span><span class="right desktop">收益 ${sign(net)} bp</span>
        </button>`;
      }).join("")}</div>`,{class:"large"});
  });
  action("branch",id=>{close();next(+id-M.branch);});
  action("distribution",()=>{
    const v=seq(),m=M.mode,isVol=m==="vol";
    const vector=v.word_ar_samples.map(r=>r[isVol?0:1]*M.u).sort((a,b)=>a-b);
    const levels=[.05,.1,.25,.5,.75,.9,.95],q=v["word_ar_"+m+"_q"][11].map(x=>x*M.u);
    const actual=isVol?M.answer?.rv[M.i]:M.answer?.net[M.i];
    const hit=isVol?vector.filter(x=>x>M.gate):vector.filter(x=>x>M.u*1e-5);
    const bins=21;
    const lo=Math.min(0,vector[0]),hi=Math.max(1,vector.at(-1),truth()?actual:0,isVol?M.gate:0);
    const left=Math.min(lo,truth()?actual:0),width=(hi-left)/bins;
    const counts=range(bins).map(()=>0);
    vector.forEach(x=>counts[clamp(Math.floor((x-left)/width),0,bins-1)]++);
    const largest=Math.max(...counts);
    const at=x=>clamp(100*(x-left)/(hi-left),0,100);
    popup(isVol?"一小时波动分布":"一小时对数收益分布",`<div class="prose"><p>${M.a} · ${md(M.t+300)} 至 ${hm(M.t+3900)}。生成的 384 条情景中，<b>${num(hit.length)}</b> 条${isVol?"超过波动线":"收涨"}，占 <b>${pc(hit.length/384)}</b>。</p>
      <div class="histogram">${counts.map((n,j)=>`<i style="height:${Math.max(0,n/largest*100)}%" title="${bp(left+width*j)} ～ ${bp(left+width*(j+1))}，${n} 条"></i>`).join("")}
      <span style="left:${at(isVol?M.gate:0)}%" title="判定线"></span>${truth()?`<span class="actual" style="left:${at(actual)}%" title="真实"></span>`:""}</div>
      <div class="between"><span>${bp(left)}</span><span>${bp(hi)}</span></div>
      <p><span class="neg">${isVol?"波动线 "+bp(M.gate):"零收益"}</span>${truth()?`　<span class="pos">真实 ${bp(actual)}</span>，位于样本第 ${num(100*vector.filter(x=>x<=actual).length/384,1)} 百分位。`:""}</p>
      <div class="receipt-list">${levels.map((x,j)=>`<div><span>${pc(x,0)} 分位</span><b>${bp(q[j],2)}</b></div>`).join("")}</div>
      <p>每个时刻的范围各自计算，可进一步核验每小时终点的实测覆盖率与整条路径的校准表现。</p><button class="lnk" data-act="check-envelopes">从整点签发重算覆盖率 ${ic("next",13)}</button>
      <div class="footer"><button class="btn" data-act="export-samples">${ic("download")}下载 384 条汇总</button><a href="#audit" class="lnk">去核对 ${ic("next",14)}</a></div></div>`);
  });
  action("w-why",()=>{
    const s=M,j=s.focus;
    if(s.part!=="past")return;
    s.probe??=S.history(s.t,s.i).then(input=>S.run(input,{trace:true,arms:["word"],draws:0})).catch(e=>{s.probe=null;throw e;});
    return Q.explain({asset:s.a,t:s.t,j,recorded:s.sealed.context[j][3],probe:s.probe,valid:()=>opened(s)});
  });
  action("change",()=>{
    const {past,k,end,j}=selection();if(!past)return;
    const ordered=[...W[k].near,...range(32).filter(x=>!W[k].near.includes(x))];
    const current=M.sealed.context[j][3];
    popup("单独替换 "+hm(end)+" 这一格的 W",`<div class="prose"><div class="row wrap">${word(current)}<h3 style="margin:0">${W[current].title}</h3><span class="meta">原词</span></div>
      <p>固定 288 组的其余分量，每次只改一个 W。先列训练词典里距离最近的四个。换出的组合可能从未在交易中出现。${lineage}</p></div>
      <div class="change-grid">${ordered.map((id,ord)=>`<button data-act="try-token" data-id="${id}" ${id===current?"disabled":""}><span>${word(id,22)}</span><span>${W[id].title}</span>${ord<4?chip("邻近","tint"):""}</button>`).join("")}</div>`,{class:"large"});
  });
  action("try-token",id=>{close();return rerun([M.focus,+id]);});
  action("rerun",()=>rerun(M.edit));
  async function rerun(edit){
    const v=M;if(v.busy)return;
    v.busy=true;$("#write-head").innerHTML=header();$("#inspector").innerHTML=inspector();
    try{
      const input=await S.history(v.t,v.i);
      const seed=v.t+(edit?0:v.runs);
      const x=await S.run(input,{seed,draws:128,batch:QPacket.batch(v.a),override:edit?[edit]:[]});
      if(!opened(v))return;
      const news=Q.sample(x);
      const disagreement=x.context.filter((r,j)=>r.some((k,c)=>k!==v.sealed.context[j][c])).length;
      const curves=Object.keys(x.arms).filter(k=>!edit||k!=="word");
      const deviation=Math.max(...curves.flatMap(k=>news.curves[k].map((z,j)=>Math.abs(z-v.sealed[k][j]))));
      news.disagreement=disagreement;
      news.replay=!edit && seed===v.t;
      news.agree=news.word_ar_samples.filter((a,j)=>a.every((x,k)=>Math.abs(x-v.sealed.word_ar_samples[j][k])<1e-4)).length;
      news.deviation=deviation;
      news.p={...v.sealed.p,...news.p};
      v.fresh=news;v.edit=edit;v.branch=0;
      if(!edit)v.runs++;
      notify(`${disagreement?disagreement+" 组与存档不同":"288 组原始编码一致"} · 已生成 384 条情景`);
    }finally{
      v.busy=false;if(opened(v))paint();
    }
  }
  action("timings",()=>{
    const v=seq();if(!v.measure)return;
    popup("浏览器端的这次计算",`<div class="prose">
      <p>一次读取 25 小时已经收盘的成交摘要，前一小时用于预热。WebAssembly 在独立工作线程计算分词与预测。用时不含首次读取权重和渲染。</p>
      <div class="receipt-list"><div><span>分词与标准化</span><b>${num(v.encodeMS,2)} ms</b></div>
        ${Object.entries(v.measure).map(([k,t])=>`<div><span>${instruments[k]}${k==="word"?"，含 384 条续写":""}</span><b>${num(t,2)} ms</b></div>`).join("")}
        <div><span>历史编码与存档一致</span><b>${288-v.disagreement} / 288</b></div>
        <div><span>同输入的分布两版最大偏差</span><b>${v.deviation.toExponential(2)}</b></div>
        ${v.replay?`<div><span>与存档一致的路径汇总</span><b>${v.agree} / 384</b></div>`:""}
        <div><span>抽样种子</span><b>${v.seed}</b></div></div>
      <p>对未替换的输入比较直接波动头 132 个网格点的概率。第一次重算复用原抽样顺序，核对每条的波动、收益和成交节奏，三项在模型单位下误差都小于 0.0001 算一致。不同运行环境的微小浮点差异可能引起个别抽样变化。再点「运行模型」会换种子。换词沿用最初的抽样顺序。</p>
      <div class="footer"><button data-act="export-input" class="btn">下载本次输入</button><button data-act="export-full" class="btn primary">下载 384 条完整续写</button></div>
      </div>`);
  });
  function file(kind,suffix="csv"){return [M.a,M.t,M.fresh?M.edit?"edited":"local":"sealed",kind].join("-")+"."+suffix;}
  action("export-input",async()=>S.download(file("input","json"),JSON.stringify(await S.history(M.t,M.i)),"application/json"));
  action("export-full",()=>{
    const v=seq();S.download(file("paths","json"),JSON.stringify({asset:M.a,origin:M.t,seed:v.seed,units:M.units,override:M.edit,curves:v.curves,seq:v.fullSeq,val:v.fullValues}),"application/json");
  });
  action("export-samples",()=>{
    const v=seq();
    S.csv(file("distribution"),[["origin","draw","rv_bp","net_log_bp","relative_trade_rate"],...v.word_ar_samples.map((r,j)=>[M.t,j+1,r[0]*M.u,r[1]*M.u,r[2]])]);
  });
  action("export-sequence",()=>{
    const rows=[["origin_unix","source","asset","part","end_beijing","I","P","D","W","label","rv_bp","return_log_bp","trades","branch","edit_position"]];
    const v=seq();
    function add(part,t,r,a){
      rows.push([M.t,model(),M.a,part,stamp(t),...r,W[r[3]].title,...a,M.branch+1,M.edit?.[0]]);
    }
    sequences().forEach((r,j)=>add("history",M.t+(j-287)*300,r,M.sealed.state[j].map((x,i)=>x*(i===2?M.units[2]:M.u))));
    v.branches[M.branch].forEach((r,j)=>add(!j?"buffer":"generated",M.t+(j+1)*300,r,v.values[M.branch][j].map((x,i)=>x*(i===2?M.units[2]:M.u))));
    if(truth())truth().seq.slice(1).forEach((r,j)=>add("observed",M.t+(j+2)*300,r,[truth().rv[j],truth().returns[j],truth().count[j]]));
    S.csv(file("tokens"),rows);
  });
  action("market-csv",()=>{
    const r=M.frame;
    S.csv("markets-"+M.t+".csv",[["origin","issued_ms","asset","last_code",...armList,"p_roll","rv_cut_bp","alarm_cut","observed_bp"],...D.assets.map((a,i)=>[M.t,r.ms,a,r.tail[i],...armList.map(k=>r.p[k][i]),r.ar[i],D.units[i][0]*D.gate,Q.settings.cut/100,truth()?M.answer.rv[i]:null])]);
  });
  Q.views.write=async(opt,host,valid)=>{
    const t=D.frames[+opt.t]?+opt.t:D.featured;
    const a=D.assets.includes(opt.a)?opt.a:"ATOM";
    const i=D.assets.indexOf(a),frame=D.frames[t],units=D.units[i],u=units[0],answer=D.answer[t],mature=!!answer;
    const idx=keys.indexOf(t);
    if(+opt.cut>0)Q.settings.cut=clamp(+opt.cut,1,60);
    if(!host.querySelector(".write"))host.innerHTML=loader("载入 "+a+" 已签发的 384 条情景");
    const sealed=await S.forecast(t,i);if(!valid())return;
    sealed.p=Object.fromEntries(armList.map(k=>[k,sealed[k][50]]));
    sealed.ar=sealed.word_ar_prob;sealed.up=sealed.word_ar_up;
    M={host,valid,frame,units,t,i,a,u,answer,mature,idx,sealed,gate:u*D.gate,
      mode:opt.mode==="price"?"price":"vol",reveal:mature&&opt.show==="1",branch:0,focus:287,part:"past",
      fresh:null,runs:0,edit:null,busy:false,overlay:true};
    Q.keys=e=>{
      if(e.key==="ArrowLeft")next(-1);
      if(e.key==="ArrowRight")next(1);
      if(e.key==="Enter"&&M.mature)Q.actions.truth();
    };
    Q.unmount=()=>{listener?.();listener=null;};
    paint();
    if(opt.focus==="bands")Q.actions["check-envelopes"]();
    if(opt.focus==="last")Q.actions.inspect();
    if(opt.focus==="why")Q.actions["w-why"]();
  };
  Object.assign(Q,{decisionLabel,effect,origins:keys});
})();
