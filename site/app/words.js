/* The vocabulary is fixed before December. All frequencies displayed here
   describe occurrences, with overlapping five-minute windows. */
(()=>{
  "use strict";
  const {S,D,W,V,ic,esc,pad,stamp,hm,md,num,pc,bp,sign,pp,sum,clamp,range,word,code,
    glyph,hues,captions,link,action,chip,segment,doc,tip,help,loader,popup,notify,$,$$}=Q;
  const checked=QData["gloss-actual"];
  // These are observed episode frequencies, never features or reader parameters.
  for(const [month,records] of Object.entries(checked.stats))records.forEach(([n,up,count],j)=>{
    W[j].prob[month].up=up/n;W[j].prob[month].count=count/n;
  });
  const keyList=["amp","count","up","buy","jump","risk"];
  const event={amp:"相对波动放大",count:"成交加速",up:"净收益为正",buy:"主动净买占优",jump:"大跳主导",risk:"波动越线"};
  const describe={
    amp:"未来一小时每五分钟的均方根波动相对过去一小时放大到 1.3 倍以上，按历史单位计，两端加 0.1。",
    count:"未来一小时平均笔数相对过去一小时超过 1.75 倍。先除以本地历史笔数单位，再在分子分母加 0.2。",
    up:"未来一小时净对数收益严格大于零。",
    buy:"未来一小时主动净买额除以总成交额与 0.1 个本地成交额单位之和，大于 0.3。",
    jump:"最大十五秒绝对收益除以小时波动与 0.1 个本地波动单位之和，大于 0.5。",
    risk:"目标期内所有 15 秒对数收益平方求和、开根号后，超过标的固定波动线。"
  };
  const modes=[["entry","32 个词"],["twins","相近走势"],["search","检索词序"]];
  const sampleFields=a=>({a:a.asset,t:a.t});
  const cross=x=>x>1?chip("越线","warn"):chip("未越线","good");
  const phraseLabel=id=>id<0?"任意":code(id);
  const pathTo=(id,o={})=>link("words",{id,...o});
  function tile(id,label="",act="lookup",idx=id){
    return `<button data-act="${act}" data-id="${idx}" class="token ${hues(id)}" aria-label="${esc(label+" "+code(id)+" "+W[id].title)}" ${tip(label+"　"+code(id)+"  "+W[id].title)}>
      ${glyph(id,29)}<b>${code(id)}</b><small>${captions[id]}</small></button>`;
  }
  function historyLine(rows,kind="lookup"){
    return `<div class="tiles demo-strip">${rows.map((r,i)=>tile(r[6],hm(r[0]),kind,kind==="lookup"?r[6]:i)).join("")}</div>`;
  }
  let M,lib;
  function hero(s){
    const back=D.frames[+s.opt.t]&&D.assets.includes(s.opt.a);
    return `<header class="page-head">
      <div><h1>行为词典</h1><p>每 5 分钟编码一次。行为词由前一小时微观成交特征生成，中文名称概括各词在历史分布中的典型走势特征。</p></div>
      <div class="row wrap">${back?`<a class="btn" href="${link("write",{a:s.opt.a,t:s.opt.t})}">${ic("prev",15)}返回 ${s.opt.a} 预报</a>`:""}
        <a class="btn" href="#retrieve">${ic("search",15)}情境检索</a>
        <button class="btn" data-act="lex-method">${ic("info",15)}怎样造词</button>
        <a class="btn" href="experiments/glossary/words.json" download>${ic("download",15)}词典 JSON</a></div></header>
      <div class="between wrap dictionary-tabs">${segment(modes,s.tab,"lex-tab")}
        <div class="row meta">2026 年 9 月词表<span class="divide"></span>12 月留出 16 个市场<span class="divide"></span>133,072 个窗口</div></div>
      <div id="lex-main"></div>`;
  }
  const wordRows=(s)=>{
    const q=s.filter.toLowerCase().trim(),list=W.filter(x=>[code(x.id),x.title,captions[x.id],x.summary,...x.tags].join(" ").toLowerCase().includes(q));
    if(s.sort==="freq")list.sort((x,y)=>y.prob.dec.n-x.prob.dec.n);
    if(s.sort==="risk")list.sort((x,y)=>y.prob.dec.risk-x.prob.dec.risk);
    return list.map(w=>`<button data-act="lookup" data-id="${w.id}" class="dict-row" aria-pressed="${w.id===s.id}">${word(w.id,20)}<span>${w.title}</span>
      <small>${s.sort==="risk"?pc(w.prob.dec.risk,0):num(w.prob.dec.n)}</small></button>`).join("")||`<div class="empty">没有匹配的词</div>`;
  };
  function nav(s){
    return `<aside class="card dict-side">
        <div class="dict-select"><label class="dict-finder">${ic("search",15)}<input type="search" id="dict-search" placeholder="编号、描述或指标" aria-label="搜索行为词"></label>
         <div class="between"><span class="meta">编号　·　名称</span><select aria-label="排序" id="sort-book"><option value="id">按编号</option><option value="freq">按频数</option><option value="risk">按越线率</option></select></div>
        </div><div class="dict-list">${wordRows(s)}</div></aside>`;
  }
  function nameplate(w){
    const {id,medians:m,prob,support,caution}=w;
    return `<div class="lex-title-area"><div class="row">
      <div class="lex-avatar ${hues(id)}">${glyph(id,52)}${code(id)}</div>
      <div><div class="row wrap"><h2>${w.title}</h2>${chip("5 位　"+id.toString(2).padStart(5,"0"))}</div>
        <p>${w.summary}</p></div></div>
       <div class="row wrap"><a href="pocket.html#${code(id)}" class="btn small" target="_blank" rel="noopener">单词接收端 ${ic("external",13)}</a><button class="btn small" data-act="lex-fingerprint">${ic("fingerprint",15)}66 项概率</button></div>
       </div>
       <div class="dict-kpi">${[
         ["小时波动 / 波动线",num(m.level,2)+"×","交易对有各自的历史单位"],
         ["成交活跃格",num(Math.round(m.active*240))+" / 240","有多少个 15 秒格发生过交易"],
         ["单跳方差占比",pc(m.jump),"最大一次 15 秒价格变动的平方占比"],
         ["末段笔数速度",num(m.pace,2)+"×","末 15 分钟与前 45 分钟的相对笔数之比，含 0.1 个单位平滑"]
       ].map(([label,val,h])=>`<div><span>${label} ${help(h)}</span><strong>${val}</strong></div>`).join("")}</div>
       <div class="dict-pairs"><span>9 月中位数，${num(prob.sep.n)} 次</span>
         <div class="row wrap">同一本词典里，中心最近的词　${w.near.slice(0,3).map(id=>`<button data-act="lookup" data-id="${id}" ${tip(W[id].title)}>${word(id,16)}</button>`).join("")}</div></div>
       ${caution?`<div class="callout warn dict-caution">${caution}</div>`:""}`;
  }
  function followup(w){
    const {dec:d}=w.prob,{markets,leader,share}=w.support.dec;
    const count=k=>num(Math.round(d[k]*d.n));
    return `<section class="card lex-truth">
      <div class="cardtop"><h2>换到 12 月，随后发生了什么</h2>
       <button class="lnk" data-act="lex-corpus" data-id="${w.id}">查 ${num(d.n)} 个原始窗口 ${ic("next",13)}</button></div>
      <div class="dict-counts">${["amp","risk","count"].map(k=>`<div><span>${event[k]} ${help(describe[k])}</span><div><b>${pc(d[k],2)}</b><small>${count(k)} 次</small></div>
          <div class="thin-fill"><i style="width:${d[k]*100}%"></i></div></div>`).join("")}</div>
      <div class="inset quick-read"><p>${w.id===0?
        "大跳发生后，已有的波动水平很高。即使后续交易放缓，也可能继续超过警戒线。":w.id===31?
        "基数很低，交易稍有恢复就能相对放大。与波动线相比，仍然很平静。":
        "比较「比刚才更剧烈」和「超过一条固定波动线」，要先看上一小时的波动水平。"}
        <button class="lnk" data-act="relative-absolute">${w.id===0?"与 W31 对照":w.id===31?"与 W00 对照":"看 W00 和 W31"} ${ic("arrow",14)}</button></p></div>
      <div class="cardfoot"><span>覆盖 ${markets} 个市场。${leader} 占 ${pc(share)}。五分钟一条，窗口有重叠。</span>
        <button class="lnk" data-act="event-rates">分月看六项结果 ${ic("external",13)}</button></div>
    </section>`;
  }
  function sameName(s,w){
    const f=w.signature[0],b=s.anchors.words[w.id],dec=w.support.dec;
    return `<section class="card vocab-reuse">
      <div class="cardtop"><h2>同一个词，换市场还能认出来吗？</h2>
         ${doc("experiments/glossary/README.md","复认方法")}</div>
      <div class="lex-bars">${w.signature.map(sig=>`<div>
        <div class="between wrap"><h3>${sig.label}</h3><span class="meta">同市场方向一致　${sig.assetsN?sig.assetsSame+" / "+sig.assetsN:"样本不足"}</span></div>
        ${[["9 月","train"],["10 月","oct"],["11 月","nov"],["12 月","dec"]].map(([label,k])=>{
          const x=sig[k];
          return `<div class="scale-bar"><span>${label}</span><div><i class="${x>0?"more":"less"}" style="width:${Math.min(50,Math.abs(x)*10)}%"></i></div><b>${sign(x,2)}</b></div>`;
        }).join("")}
      </div>`).join("")}</div>
      <div class="inset signature-note"><p>控制过去一小时的波动档后，用 9 月标准差衡量偏离。12 月的 32 个词中，29 个保留了第一项特征的方向，14 项特征联合匹配时有 12 个词保持原编号对应。</p>
        <p>旧词表在过去记录上对齐后，对 ${code(w.id)} 的平均召回率为 <b>${pc(b.recall,2)}</b>。12 本旧词表都在同一批 12 月数据上比对。</p></div>
      <div class="cardfoot"><span>右侧柱为偏高，左侧为偏低。分市场比较至少需要 20 次且覆盖 3 天。</span>
      <button class="lnk" data-act="lex-reuse">看跨月复认 ${ic("next",14)}</button></div>
     </section>
     <section class="card">
       <div class="cardtop"><h2>能认出熟悉的行为吗？</h2><span class="meta">用 11 条手工规则对照</span></div>
       <div class="scroll"><table><thead><tr><th>常见标签</th><th>9 月全体</th><th>9 月本词</th><th>12 月本词</th></tr></thead>
       <tbody>${w.tagRates.map(r=>`<tr><td>${r.label}</td><td>${pc(r.base)}</td><td>${pc(r.train)}</td><td>${pc(r.dec)}</td></tr>`).join("")}</tbody></table></div>
       <div class="cardfoot"><span>行为词由未来条件概率分布聚类自然涌现，名称与手工标签仅用于可读性解释，不参与编码过程。</span>${doc("experiments/glossary/词典.md","展开 32 词索引")}</div>
      </section>`;
  }
  function micro(series,ticks=false,series2=null){
    const a=series,b=series2||[],len=Math.max(a.length,b.length);
    const max=Math.max(.01,...a,...b),min=Math.min(-.01,...a,...b);
    const x=j=>6+488*j/Math.max(1,len-1),y=v=>7+108*(max-v)/(max-min);
    const shape=(v,color)=>`<path d="M${v.map((t,j)=>x(j)+","+y(t)).join("L")}" stroke="${color}" stroke-width="2.3" vector-effect="non-scaling-stroke" stroke-linecap="round" stroke-linejoin="round" fill="none"/><circle cx="${x(len-1)}" cy="${y(v.at(-1))}" r="4.2" fill="${color}" stroke="white" stroke-width="1.5"/>`;
    return `<svg viewBox="0 0 500 123" preserveAspectRatio="none" class="mini-series" aria-label="累计变化，起点为零" role="img">
        ${range(5).map(j=>`<line x1="${x(j*(len-1)/4)}" x2="${x(j*(len-1)/4)}" y1="4" y2="120" stroke="#e3e8f2" stroke-dasharray="3 5"/>`).join("")}
        <line x1="5" x2="495" y1="${y(0)}" y2="${y(0)}" stroke="#c5cee1" stroke-dasharray="4 4"/>
        ${shape(a,"#3656cc")}${b.length?shape(b,"#ae6129"):""}
        </svg>`;
  }
  const cum=rows=>{let x=0;return [0,...rows.map(r=>x+=r[1])];};
  function rowsDetail(rows){
    return `<div class="scroll"><table><thead><tr><th>闭合时点</th><th>行为词</th><th>位移 / bp</th><th>波动 / bp</th><th>笔数</th><th>净买占比</th></tr></thead>
       <tbody>${rows.map(r=>`<tr><td>${hm(r[0])}</td><td><button data-act="lookup" data-id="${r[6]}">${word(r[6],18)}</button></td>
          <td>${sign(r[1],2)}</td><td>${num(r[2],2)}</td><td>${num(r[3])}</td><td>${pc(r[5])}</td></tr>`).join("")}</tbody></table></div>`;
  }
  function sliceShow(x,side="history"){
    const path=x[side],after=side==="future",ar=cum(path),maxTrades=Math.max(1,...path.map(r=>r[3]));
    return `<div class="slice-line">
      <div class="between wrap"><div class="row"><b>${x.asset} / USDT</b> <span class="meta">${md(path[0][0]-300)} – ${hm(path.at(-1)[0])}</span></div>
        <div class="meta">累计收益　<b>${sign(ar.at(-1),2)} bp</b></div></div>
      ${micro(ar)}
      <div class="slice-counts">${path.map(r=>`<i style="height:${Math.max(3,r[3]*100/maxTrades)}%" ${tip(hm(r[0])+"　"+num(r[3])+" 笔　"+bp(r[2])+" 波动")}></i>`).join("")}</div>
      ${historyLine(path)}
      <div class="between wrap slice-caption"><span>价格从零累计，底部柱高表示各五分钟的成交笔数。</span>
        <span>小时波动 / 线　<b>${num(after?x.futureLevel:x.pastLevel,3)}</b></span></div>
    </div>`;
  }
  function entryExample(s){
    const w=W[s.id],x=s.stage==="train"?w.trainingSample:w.sample;
    return `<section class="card">
       <div class="cardtop"><h2>离词中心最近的一次 <span class="meta">${word(s.id,18)}</span></h2>
         ${segment([["test","12 月新市场"],["train","9 月构词样本"]],s.stage,"word-stage")}</div>
       <div class="lex-sample">
         ${sliceShow(x,s.path)}
         <div class="between wrap"><div class="row wrap">${segment([["history","过去一小时"],["future","真实下一小时"]],s.path,"word-period")}
           <button class="lnk" data-act="word-data">逐块明细 ${ic("external",13)}</button></div>
           <span class="meta">间隔五分钟再观察</span>
         </div>
        </div>
       <div class="cardfoot"><span>按编码距离选例。点击任一词会打开对应词条。</span>
         <button class="lnk" data-act="word-pair">找走势相近的另一只 ${ic("next",14)}</button></div>
      </section>`;
  }
  function renderEntry(s){
    const w=W[s.id];
    $("#lex-detail").innerHTML=`<section class="card dictionary-top">${nameplate(w)}</section>
      ${followup(w)}<div id="lex-sample">${entryExample(s)}</div>${sameName(s,w)}`;
    $$(".dict-row").forEach(b=>b.setAttribute("aria-pressed",+b.dataset.id===w.id));
    $("#dict-phone").value=String(s.id);
    const item=$('.dict-row[aria-pressed="true"]');
    const box=$(".dict-list");
    if(item&&box.offsetHeight>0&&(item.offsetTop<box.scrollTop||item.offsetTop+item.offsetHeight>box.scrollTop+box.clientHeight))
       box.scrollTop=Math.max(0,item.offsetTop-box.clientHeight/2);
  }
  function entry(s){
    $("#lex-main").innerHTML=`<div class="dict-layout">${nav(s)}
      <select id="dict-phone" aria-label="选择行为词">${W.map(w=>`<option value="${w.id}">${code(w.id)}　${w.title}　·　${num(w.prob.dec.n)} 次</option>`).join("")}</select>
      <div class="stack dict-page" id="lex-detail"></div></div>`;
    renderEntry(s);
    const redraw=()=>{$(".dict-list").innerHTML=wordRows(s);};
    $("#dict-search").oninput=e=>{s.filter=e.target.value;redraw();};
    $("#sort-book").onchange=e=>{s.sort=e.target.value;redraw();};
    $("#dict-phone").onchange=e=>Q.actions.lookup(e.target.value);
  }
  function statTable(w){
    return `<div class="scroll"><table>
      <thead><tr><th>后续事件</th><th>词中心</th><th>9 月</th><th>10 月</th><th>11 月</th><th>12 月</th></tr></thead>
       <tbody>${keyList.map(k=>`<tr><td>${event[k]} ${help(describe[k])}</td>
         ${["book","sep","oct","nov","dec"].map(key=>`<td>${pc(w.prob[key][k],2)}</td>`).join("")}</tr>`).join("")}
         <tr><td>出现次数</td><td>—</td>${["sep","oct","nov","dec"].map(key=>`<td>${num(w.prob[key].n)}</td>`).join("")}</tr></tbody>
       </table></div>
       <div class="prose"><p>词中心是构词期同词的模型预测平均值。最后一行事件用固定的波动线，编码器没有直接训练这一列。12 月是未参与训练的市场。以上为各月未控制当前波动水平时的边缘发生频率。历史统计按${doc("experiments/meaning/ties/README.md","价格与笔数复核")}处理平盘和相等门槛，冻结的词中心保留原训练口径。</p></div>`;
  }
  function fingerprint(w){
    const labels={amplitude:"相对波动",count:"相对笔数",body:"净位移",flow:"净主动买",jump:"最大跳动"};
    const parse=j=>{
      const [_,metric,duration,threshold]=V.labels66[j].match(/([a-z]+)(\d+)>(.+)/);
      return [labels[metric]+" > "+threshold,duration*5];
    };
    return `<div class="prose">
      <div class="finger-line"><span class="lex-avatar ${hues(w.id)}">${glyph(w.id,67)}</span>
       <p>每条竖线对应一个问题。线越高，这个词对该事件的中心概率在 32 个词中排得越靠前。下表的紫色数字标出七个问题。</p></div>
      <div class="row wrap finger-key">${V.strokes.map(j=>`<span>${parse(j)[1]} 分钟 ${parse(j)[0]}</span>`).join("")}</div>
      <div class="scroll"><table class="signature-grid">
        <thead><tr><th>事件</th><th>5 分钟</th><th>15 分钟</th><th>60 分钟</th></tr></thead>
        <tbody>${range(22).map(j=>`<tr><td>${parse(j)[0]}</td>
          ${[j,j+22,j+44].map(k=>`<td class="${V.strokes.includes(k)?"finger-active":""}" style="background:rgba(52,88,203,${.17*w.profile[k]})">${pc(w.profile[k],2)}</td>`).join("")}</tr>`).join("")}</tbody>
      </table></div>
      <p>每组有 22 个门槛。净位移和最大跳动按同期波动归一，净主动买按成交额归一。5 和 15 分钟从下一刻起，60 分钟先留 5 分钟缓冲。竖线只帮助阅读编码器，配色和中文名没有喂给模型。</p>
      ${doc("src/language/tape.py","目标公式")}</div>`;
  }
  action("lex-fingerprint",()=>popup(code(M.id)+" 的 66 项条件概率",fingerprint(W[M.id]),{class:"large"}));
  action("word-stage",k=>{M.stage=k;M.path="history";$("#lex-sample").innerHTML=entryExample(M);});
  action("word-period",k=>{M.path=k;$("#lex-sample").innerHTML=entryExample(M);});
  action("word-data",()=>{
    const x=M.stage==="train"?W[M.id].trainingSample:W[M.id].sample;
    popup(x.asset+"　"+(M.path==="future"?"实际走势":"历史走势"),rowsDetail(x[M.path]),{class:"large"});
  });
  action("event-rates",()=>popup(code(M.id)+" 后的行情",statTable(W[M.id]),{class:"large"}));
  action("relative-absolute",()=>{
    popup("波动放大和越线，哪一个更危险？",`<div class="prose"><p>从很低的起点翻倍，也可能比一场已经降温的冲击安静。以下用同一批 12 月记录核对。</p>
      <div class="grid2">${[0,31].map(id=>{
        const w=W[id],z=w.prob.dec;
        return `<div class="card pad"><div class="row wrap">${word(id)}<b>${w.title}</b></div>
          <p>${num(z.n)} 个后续小时</p>
          ${[["amp","相对放大"],["risk","绝对越线"]].map(([k,t])=>`<div class="relative-result">${t}<b>${num(Math.round(z.n*z[k]))} 次　${pc(z[k],2)}</b><div class="thin-fill"><i style="width:${z[k]*100}%"></i></div></div>`).join("")}
          <button class="lnk" data-act="lookup" data-id="${id}">打开词条 ${ic("next",13)}</button></div>`;
      }).join("")}</div><p>${describe.amp}${describe.risk} 两项使用同一段未来行情。相邻的起报时段会重叠。</p></div>`,{class:"large"});
  });
  action("lex-method",()=>popup("这里的词是怎样学的",`<div class="prose">
      <h3>看过去的一小时</h3>
      <p>交易逐笔汇成 15 秒格。每五分钟读一次之前 5、15、30、60 分钟的 64 个量。I 记录当前强度，P 记录笔数节奏，D 记录净移动和最大单跳。这三个分量可以用训练期统计还原到近似数值。</p>
      <h3>比较未来的条件分布</h3>
      <p>9 月训练时，每段历史都有已经发生的后续结果。小网络用它们学习 5、15、60 分钟共 66 个概率。把网络给出的概率向量相近的窗口聚成 32 组，这个组号就是 W。10 月开始应用时只需过去行情。</p>
      <p>模型只收到这个整数。彩色竖线表示七项概率在 32 个中心里的排名，名称根据构词月历史中位数拟定。词号按相对波动放大概率排序，绝对风险需结合当前波动水平 R 综合判断。</p>
      <h3>用一段词序预测</h3>
      <p>词典展示词出现时的统计现象。完整模型同时读过去 24 小时的四种分量和交易时钟。要检验有无 W 的差异，应让两个版本在同一批历史上独立重训。</p>
      <a href="#lab" class="lnk">看对照实验 ${ic("arrow",14)}</a>　${doc("experiments/glossary/README.md","词义和跨市场复认")}</div>`));
  action("lex-reuse",()=>{
    const s=M,k=s.id,b=s.anchors.words[k];
    popup("旧词典会认出 "+code(k)+" 吗？",`<div class="prose">
       <p>先在 10–11 月原市场把各本旧词表的编号做一一匹配。12 月共 ${num(b.n)} 条历史在新词表上被认作 ${code(k)}。给旧词表同一份输入，检查它会给出哪个旧编号。</p>
       <div class="scroll"><table><thead><tr><th>旧表检验月</th><th>与当前词对应的旧号</th><th>重合次数</th><th>召回率</th></tr></thead>
         <tbody>${b.byBook.map((n,i)=>`<tr><td>${new Date(Date.UTC(2025,7+i,1)).toISOString().slice(0,7)}</td><td>${pad(b.peers[i])}</td><td>${num(n)}</td><td>${pc(n/b.n)}</td></tr>`).join("")}</tbody></table></div>
       <p>词义方向有时很接近，具体哪些窗口落到同一词号仍会改变。全部词的平均逐条一致率为 ${pc(s.anchors.summary.overlap)}。旧表月是其评估月份，非训练月份。</p></div>`);
  });


  function cue(s){
    return `<div class="between wrap lex-taskline">
       ${segment([["different","INJ 与 THETA"],["similar","MANA 与 XTZ"],["micro","同一市场的两天"]],s.pair,"pair-select")}
       <button class="btn small" data-act="lex-reveal">${ic(s.revealed?"hide":"eye",15)}${s.revealed?"收起真实结果":"揭晓真实结果"}</button>
     </div>`;
  }
  function pairstage(s){
    const pair=s.matches.examples[s.pair];
    const {a,b,match:m}=pair,similar=s.pair==="similar",sides=[a,b];
    const entry=(label,fn)=>`<tr><td>${label}</td>${sides.map(x=>`<td>${fn(x)}</td>`).join("")}</tr>`;
    return `<section class="card lex-compare">
       <div class="cardtop">
         <h2>${similar?"价格和成交覆盖都接近，末段发生了什么？":"走势接近，成交也一样密集吗？"}</h2>
         <span class="meta">${stamp(a.t).slice(0,16)} 截止　·　同为 R${a.r}</span>
       </div>
       <div class="lex-compare-grid">
        <div class="twin-chart">
         <div class="between wrap"><h3>价格走过的路线</h3><div class="row"><span class="legend-side">${a.asset}</span><span class="legend-side alt">${b.asset}</span></div></div>
         ${micro([0,...a.path],false,[0,...b.path])}
         <div class="between meta"><span>${hm(a.t-3600)}</span>累计收益 / 各自小时波动<span>${hm(a.t)}</span></div>
         <div class="twin-facts">
           <p>按各自历史单位，一小时波动只差 <b>${pc(m.hourRatio-1)}</b>，笔数只差 <b>${pc(m.activityRatio-1)}</b>。下图把时间放大到 15 秒。</p>
           <div class="legend-row"><i></i> 无交易 <i class="active1"></i> 一笔 <i class="active2"></i> 2 至 9 笔 <i class="active3"></i> 至少十笔</div>
           ${sides.map(x=>{
              const rows=s.corpus.trace[x.asset];
              return `<div class="twin-heat">
                <div class="between"><b>${x.asset}</b><span>有成交　${rows.filter(n=>n).length} / 240 格</span></div>
                <div class="activity-box">${rows.map((n,j)=>`<i class="active${n===0?0:n===1?1:n<10?2:3}" ${tip(hmsAct(a.t-3600+j*15)+"　"+num(n)+" 笔")}></i>`).join("")}</div></div>`;
           }).join("")}
           <div class="meta">每行 40 格，合计十分钟。从左向右读。</div>
         </div>
        </div>
        <div class="twin-values">
         <div class="scroll"><table><thead><tr><th>同一时刻</th><th>${a.asset}</th><th>${b.asset}</th></tr></thead><tbody>
           ${entry("最近的词",x=>`<button data-act="lookup" data-id="${x.w}">${word(x.w,20)}</button>`)}
           ${entry("波动 / 线",x=>num(x.pastLevel,3))}
           ${entry("最后 5 分钟",x=>"I"+pad(x.ipd[0])+" P"+pad(x.ipd[1])+" D"+pad(x.ipd[2]))}
           ${entry("相对笔均金额",x=>num(x.observed.size,2)+"×")}
           ${entry("主动净买占比",x=>pc(x.observed.flow,2))}
           ${entry("末段笔数速度",x=>pc(x.observed.pace))}
           ${entry("只读波动档 R",x=>pc(x.baseRisk,2))}
           ${entry("再读一个词 W",x=>`<b>${pc(x.wordRisk,2)}</b>`)}
           ${similar?entry("已知 R 和 H",x=>pc(x.tables["r+h"].p,2))+entry("再读 W",x=>pc(x.tables["r+h+w"].p,2)):""}
           ${s.revealed?entry("随后波动 / 线",x=>num(x.futureLevel,3))+entry("真实结果",x=>cross(x.futureLevel)):""}
         </tbody></table></div>
         <div class="inset"><p>${similar?"两只的成交覆盖率接近。XTZ 的末段笔数速度更低，MANA 的平均每笔金额更大。H 包含六小时相对波动和末五分钟方差比。":
              "THETA 的交易挤在较少的时间格里，平均每笔金额更大，主动卖出也更多。这里用 R 和 W 查历史频率，读者没有看到整段历史。"}</p>
          <p>${s.revealed?"本例直观展示两类行为词的微观结构差异，全月校准精度见跨月验证评估。":"先猜两只谁的波动会越线，点上方「揭晓真实结果」。"}</p>
          <div class="row wrap">${sides.map(x=>`<a href="${link("codec",{type:"month",...sampleFields(x)})}" class="btn small">用 24 小时重算 ${x.asset} ${ic("next",13)}</a>`).join("")}</div>
         </div>
        </div>
       </div>
       <div class="cardfoot"><span>匹配规则基于历史特征确定，按时间顺序选取首个符合条件的实例（全集共 ${pair.n} 对）。</span>
          ${doc("experiments/glossary/README.md","匹配条件和完整样本")}</div>
    </section>`;
  }
  const hmsAct=t=>stamp(t).slice(11);
  function packedBars(b,show){
    return `<div class="market-match">${b.endMinute.map((m,j)=>j===12?`<span>+5</span>`:(!show&&j>=13?`<span class="unknown">?</span>`:`<div ${tip((m>0?"+":"")+m+" 分钟\n未成交 "+b.empty[j]+" 格，有成交末价未变 "+b.unchanged[j]+" 格，末价变化 "+b.changed[j]+" 格")}>
       <i style="height:${b.empty[j]*5}%"></i><i style="height:${b.unchanged[j]*5}%"></i><i style="height:${b.changed[j]*5}%"></i>
       </div>`)).join("")}</div>
       <div class="axis-match"><span>前 60 分钟</span><span>缓冲</span><span>后 15 分钟</span></div>`;
  }
  function pairedMicro(s){
    const grp=s.cases[s.cohort],pair=grp[s.index],both=[pair.high,pair.low],at=s.cohort==="client"&&s.index===0;
    const metric=(x,k)=>pc(x.probabilities[k]);
    const d=(pair.high.future.unchanged-pair.low.future.unchanged);
    return `<section class="card">
      <div class="cardtop">
        <div><h2>有交易，末价却没变</h2><p class="meta">预测下一段的 60 个 15 秒格中，这种情况占几成。W 训练时没学过这个标签。</p></div>
        <div class="row wrap">
        ${segment([["client","原 16"],["cohort","另 32"],["early","早一年"]],s.cohort,"pair-cohort")}
        <select id="choose-case" aria-label="同市场前后配对">${grp.map((q,j)=>`<option value="${j}" ${s.index===j?"selected":""}>${q.symbol.slice(0,-4)}　${q.period}</option>`).join("")}</select>
        </div>
      </div>
      <div class="match-definitions">
        <b>${pair.symbol.slice(0,-4)} / USDT</b>
        <div class="legend-row"><i></i> 无成交　<i class="has"></i> 有成交，末价未变　<i class="moved"></i> 末价变了</div></div>
      <div class="match-grid">${both.map((x,i)=>`<div>
         <div class="between wrap">
           <h3>${stamp(x.t).slice(0,16)}</h3>
           <div class="row"><span class="meta">I${pad(x.codes.I)}　P${pad(x.codes.P)}　D${pad(x.codes.D)}</span>${chip("当月 W"+pad(x.codes.W),"tint")}</div></div>
         ${packedBars(x.bars,s.revealed)}
         <div class="triple-match">
           ${[["总成交",num(x.history.trades)+" 笔"],["有交易",num(x.history.active)+" 格"],["末价变动",num(x.history.changed)+" 格"]].map(([n,y])=>`<div><span>${n}</span><b>${y}</b></div>`).join("")}
         </div>
         <div class="match-vote">${[["只读 I / P / D",metric(x,"B")],["再读 W",metric(x,"W")],["改读历史占比的 5 位码",metric(x,"equal")],["真实占比",s.revealed?pc(x.future.unchanged/60)+"　("+x.future.unchanged+" / 60)":"待揭晓"]].map(([label,v])=>`<div><span>${label}</span><b>${v}</b></div>`).join("")}</div>
      </div>`).join("")}</div>
      <div class="inset pair-explain"><p>${s.revealed?
        `在这对里，加词版把前者的预测抬得更高，实际占比${d===0?"相同":d>0?"也更高":"恰好更低"}。${at?"两个概率却都低估了实际水平。":""}`:
        "两次观察来自同一市场，两次最后一组的强度、节奏、方向完全相同。先看上面三个预测，再揭晓结果。"}
        每柱代表 5 分钟内各类 15 秒格的数量，柱内的堆叠不表示时间顺序。</p>
        <p>在新 32 个市场的 89,601 对样本里，加词让两次预测的平均水平更准，却把两者之间的差距拉得过大。直接传过去一小时这种成交的占比，更适合这个具体任务。</p></div>
      <div class="cardfoot"><span>12 对案例按历史相似度与预报分歧筛选；模型每月滚动重训，词号在当月词典内对齐比较。</span>${doc("experiments/events/README.md","查 211,689 对的分解")}</div>
      </section>`;
  }
  function twins(s){
    $("#lex-main").innerHTML=cue(s)+(s.pair==="micro"?pairedMicro(s):pairstage(s));
    const c=$("#choose-case");
    if(c)c.onchange=e=>{s.index=+e.target.value;s.revealed=false;twins(s);};
  }
  action("word-pair",()=>{
    const c=W[M.id].contrast;
    const items=[c.a,c.b];
    popup("相同波动档里的两个词",`<div class="prose"><p>同一时刻，过去 1 小时的波动相差 ${pc(c.match.hourRatio-1)}，相对笔数相差 ${pc(c.match.activityRatio-1)}。同为 R${pad(c.a.r)}。${c.a.stage==="dec"?"这对来自 12 月留出市场。":"12 月没有可用配对，此例来自 11 月。"}</p>
      ${items.map(x=>sliceShow(x)).join("")}
      <p>按历史特征筛选。${items.map(x=>`${x.asset} 是 ${code(x.w)}，随后波动为警戒线的 ${num(x.futureLevel,3)} 倍`).join("。")}。</p>
      <button class="lnk" data-act="lex-tab" data-id="twins">看逐个 15 秒格的对照 ${ic("arrow",15)}</button>
      </div>`,{class:"large"});
  });
  action("lex-reveal",()=>{M.revealed=!M.revealed;twins(M);});
  action("pair-select",id=>{M.pair=id;M.revealed=false;twins(M);});
  action("pair-cohort",id=>{M.cohort=id;M.index=0;M.revealed=false;twins(M);});


  async function corpus(){
    if(lib)return lib;
    const raw=await S.file("corpus");
    const sources=raw.assets.map((a,i)=>{
      const t={a,u:raw.units[i],i};
      for(const k of ["code","labels","level","R","active","jump","rv","ret","count","flow"])t[k]=S.row(raw[k],i);
      const patch=checked.patch[i];
      for(let j=0;j<patch.length;j+=2)t.labels[patch[j]]=patch[j+1];
      return t;
    });
    return lib={...raw,sources};
  }
  function parse(q){
    if(!q)return [];
    return String(q).split(".").map(x=>x==="*"||x==="-1"?-1:Number(x)).filter(x=>Number.isInteger(x)&&x>=-1&&x<32).slice(-12);
  }
  function occurrence(s){
    const {sources,pre,start,n}=s.corpus;
    const q=s.phrase,last=q.at(-1);
    const hit=[],risk=range(32).map(()=>({n:0,events:0})),hist=Array(32).fill(0),days=new Set(),count=new Set();
    let next=0,active=0;
    const tallies=[0,0,0,0,0,0];
    for(const data of sources){
      if(s.symbol!==""&&s.symbol!==data.a)continue;
      for(let v=0;v<n;v+=s.hours?12:1){
        const j=pre+v;
        if(last!==-1&&data.code[j]!==last)continue;
        const r=data.R[j],ref=risk[r];
        if(s.cond>=0&&r!==s.cond)continue;
        ref.n++;
        ref.events+=(data.labels[v]>>5)&1;
        let same=true;
        for(let k=0;k<q.length-1;k++){
          if(q[k]>=0&&q[k]!==data.code[j-q.length+1+k]){same=false;break;}
        }
        if(!same)continue;
        const t=start+v*300;
        hit.push({data,t,j,v,r});
        days.add(Math.floor(t/86400));
        count.add(data.i);
        hist[r]++;
        active+=data.active[j];
        for(let k=0;k<6;k++)tallies[k]+=(data.labels[v]>>k)&1;
      }
    }
    const total=hit.length;
    const expected=sum(risk.map((r,j)=>r.n?hist[j]*r.events/r.n:0));
    hit.sort((a,b)=>a.t-b.t||a.data.i-b.data.i);
    const freq=Array(32).fill(0);
    for(const x of hit)freq[x.data.code[x.j+1]]++;
    s.items=hit;s.page=0;s.summary={tallies,total,expected,days:days.size,markets:count.size,freq,active,base:sum(risk.map(a=>a.n))};
  }
  function queryTools(s){
    return `<div class="card query-builder">
       <div class="cardtop"><h2>在留出市场中检索</h2>
         <div class="row wrap">
          <select id="window-asset" aria-label="限定市场"><option value="">全部市场</option>${s.corpus.assets.map(a=>`<option value="${a}" ${a===s.symbol?"selected":""}>${a}</option>`).join("")}</select>
          <select id="window-bin" aria-label="限定波动档"><option value="-1">全部波动档</option>${range(32).map(id=>`<option value="${id}" ${id===s.cond?"selected":""}>R${pad(id)}</option>`).join("")}</select>
          ${segment([["any","每五分钟"],["hour","整点"]],s.hours?"hour":"any","window-time")}
        </div></div>
       <div class="query-strip">
        <div class="row wrap">${s.phrase.map((w,i)=>`${i?ic("next",13):""}<div class="query-token">
           <button data-act="query-change" data-id="${i}" aria-label="更改第 ${i+1} 个词">${w<0?chip("任意词"):word(w,20)} ${ic("down",12)}</button>
           ${s.phrase.length>1?`<button data-act="query-delete" data-id="${i}" aria-label="删除第 ${i+1} 个词">${ic("close",13)}</button>`:""}</div>`).join("")}
           <button data-act="query-change" data-id="${s.phrase.length}" class="btn small" ${s.phrase.length>=12?"disabled":""}>${ic("plus",14)}加词</button>
           ${s.phrase.length>1?`<button class="btn small quiet" data-act="query-reverse">${ic("swap",14)}倒序</button>`:""}</div>
          <button data-act="query-out" class="lnk" ${!s.items.length?"disabled":""}>${ic("download",14)}匹配结果 CSV</button></div>
       <div class="query-suggest"><span>试查</span>${[["冲击后降温","2.0"],["连续三次 W19","19.19.19"],["停顿后跳动","24.-1.19"],["极静","31"]].map(([name,k])=>`<button class="lnk" data-act="query-example" data-id="${k}">${name}</button>`).join("")}<span>最多连续 12 组，任意词占一个五分钟位置。</span></div>
      </div>`;
  }
  function queryStats(s){
    const stats=s.summary,{total,tallies:z,markets,days,expected,freq,base}=stats;
    if(!total)return `<div class="card empty"><div class="center">没有找到完整匹配的片段。<br><button class="lnk" data-act="query-last">解除筛选，只查末词</button></div></div>`;
    const best=range(32).sort((i,j)=>freq[j]-freq[i]).slice(0,5).filter(i=>freq[i]>0);
    const main=z[5]/total;
    return `<div class="concord-grid">
       <div class="card query-stats">
         <div class="between wrap"><h3>匹配 ${num(total)} 次</h3><span class="meta">涉及 ${markets} 个市场，${days} 个 UTC 日期</span></div>
         <div class="q-probs">${[0,1,5].map(i=>`<div><span>${event[keyList[i]]} ${help(describe[keyList[i]])}</span><strong>${pc(z[i]/total)}</strong><small>${num(z[i])} 次</small></div>`).join("")}</div>
         <p>${s.phrase.length>1?`在相同的末词和波动档构成下，忽略前面的词，参考越线率为 <b>${pc(expected/total,2)}</b>，相差 ${pp(main-expected/total,2)}。${help("先在所有符合市场和时点选择的样本内，统计相同末词各档的越线率，再按完整词序命中的 R 档分布加权。参考组包含当前结果。")}`:
         "每个记录对应一个截止时点，再留五分钟，观察之后一小时的真实结果。可点「加词」检索组合。"}</p>
       </div>
       <div class="card query-next">
         <div class="between wrap"><h3>随后五分钟写下哪些词</h3><span class="meta">出现最多的五种</span></div>
         ${best.map(i=>`<button class="freq" data-act="query-more" data-id="${i}" ${tip("接上 "+code(i)+" 再检索")}>${word(i,17)}
           <span>${captions[i]}</span><div class="thin-fill"><i style="width:${freq[i]*100/total}%"></i></div><b>${pc(freq[i]/total)}</b>${ic("plus",13)}</button>`).join("")}
       </div>
      </div>
      <div class="callout ${total<30?"warn":""} query-cut">${total<30?"匹配样本较稀疏。":""}以上为历史片段检索的条件发生频率统计。${s.hours?"相邻整点目标不重叠。":"相邻五分钟的目标共享 55 分钟。"}展示已发生历史形态的相似性检索，跨期泛化增量评估见 <a class="lnk" href="#lab">样本外实验</a>。</div>
      <section class="card" id="hits">${results(s)}</section>`;
  }
  const perPage=12;
  function barStrip(data,j){
    const a=data.code.slice(j-11,j+1),k=a.length;
    return `<div class="mini-strip">${a.map((id,r)=>`<i class="${hues(id)}" ${tip((r===k-1?"末词":(-5*(k-r-1))+" 分钟")+"　"+code(id)+"　"+W[id].title)}>${pad(id)}</i>`).join("")}</div>`;
  }
  function results(s){
    const hit=s.items,j=s.page*perPage;
    return `<div class="cardtop"><h3>原始片段</h3>
       <div class="row"><span class="meta">${num(j+1)}–${num(Math.min(j+perPage,hit.length))} / ${num(hit.length)}</span>
         <button class="btn icon small" aria-label="前一页" data-act="q-step" data-id="-1" ${j===0?"disabled":""}>${ic("prev",14)}</button>
         <button class="btn icon small" aria-label="后一页" data-act="q-step" data-id="1" ${j+perPage>=hit.length?"disabled":""}>${ic("next",14)}</button></div>
       </div><div class="scroll"><table class="concord">
        <thead><tr><th>北京时间</th><th>市场</th><th>波动档</th><th class="left">截至起报的 12 个行为词</th><th>后续波动 / 线</th><th>结果</th><th>按当时历史</th></tr></thead>
        <tbody>${hit.slice(j,j+perPage).map(({t,j:idx,data,v,r},i)=>`<tr>
         <td><button class="table-link" data-act="q-open" data-id="${i+j}">${md(t)} ${ic("next",12)}</button></td>
         <td>${data.a}</td><td>R${pad(r)}</td><td>${barStrip(data,idx)}</td><td>${num(data.level[v],3)}</td>
         <td>${cross(data.level[v])}</td><td><a class="lnk" href="${link("codec",{type:"month",a:data.a,t})}">重算 ${ic("next",13)}</a></td>
        </tr>`).join("")}</tbody>
       </table></div>`;
  }
  function keep(s){
    history.replaceState(null,"",link("words",{tab:"search",q:s.phrase.join("."),market:s.symbol||null,cond:s.cond>=0?s.cond:null,period:s.hours?"hour":null,a:s.opt.a,t:s.opt.t}));
  }
  function concordance(s){
    occurrence(s);keep(s);
    $("#lex-main").innerHTML=queryTools(s)+queryStats(s);
    $("#window-asset").onchange=e=>{s.symbol=e.target.value;concordance(s);};
    $("#window-bin").onchange=e=>{s.cond=+e.target.value;concordance(s);};
  }
  function gotoPhrase(v){
    location.hash=link("words",{tab:"search",q:String(v),a:M.opt.a,t:M.opt.t});
  }
  action("query-more",id=>{
    M.phrase=[...M.phrase,+id].slice(-12);concordance(M);
  });
  action("query-change",n=>{
    const s=M;
    Q.pick(+n===s.phrase.length?"在末尾加一个词":"替换第 "+(+n+1)+" 个词",[-1,...range(32)].map(id=>({
      text:id===-1?"任意词 *":code(id)+" "+W[id].title+" "+W[id].summary,
      html:id===-1?chip("任意词")+" 占一个五分钟位置":word(id,22)+W[id].title+"<span>"+num(W[id].prob.dec.n)+" 次</span>",
      select:()=>{s.phrase[+n]=id;concordance(s);}
    })),"输入编号或描述");
  });
  action("query-reverse",()=>{M.phrase.reverse();concordance(M);});
  action("query-delete",n=>{if(M.phrase.length>1)M.phrase.splice(+n,1);concordance(M);});
  action("query-example",key=>{M.phrase=parse(key);M.symbol="";M.cond=-1;concordance(M);});
  action("query-last",()=>{M.phrase=M.phrase.slice(-1);M.symbol="";M.cond=-1;M.hours=false;concordance(M);});
  action("window-time",k=>{M.hours=k==="hour";concordance(M);});
  action("q-step",k=>{M.page+=+k;$("#hits").innerHTML=results(M);});
  action("query-out",()=>{
    const rows=M.items.map(({t,v,j,data:d,r})=>[d.a,t,stamp(t,0),r,d.code.slice(j-11,j+1).map(code).join(" "),d.code[j+1],d.level[v],...range(6).map(k=>(d.labels[v]>>k)&1)]);
    S.csv("December-"+M.phrase.map(w=>w<0?"any":code(w)).join("_")+".csv",
       [["asset","origin_seconds","origin_utc","R","past_words","next_word","rv_over_gate",...keyList],...rows]);
  });
  action("q-open",i=>{
    const {data:d,t,v,r,j}=M.items[i];
    const g=h=>[t+h*300,d.ret[j+h],d.rv[j+h],d.count[j+h],null,d.flow[j+h]/10000,d.code[j+h]];
    const x={t,asset:d.a,history:range(12).map(h=>g(h-11)),future:range(12).map(h=>g(h+2)),futureLevel:d.level[v]};
    x.pastLevel=Math.sqrt(sum(x.history.map(c=>c[2]**2)))/(d.u[0]*D.gate);
    popup(d.a+"　"+stamp(t).slice(0,16),`<div class="prose">
       <p>截止时的波动档 R${pad(r)}。以下还原前后一小时，中间五分钟为缓冲期，出现 ${word(d.code[j+1],18)}。</p>
       ${sliceShow(x)}${sliceShow(x,"future")}
       <div class="row wrap"><a class="btn primary" href="${link("codec",{type:"month",t,a:d.a})}">取出过去 24 小时的词重跑</a>
       <button data-act="q-load" data-id="${i}" class="btn">检索这段的末三词</button></div>
       <details style="margin-top:18px"><summary>查看 12 个历史块</summary>${rowsDetail(x.history)}</details>
       <details><summary>查看 12 个真实结果块</summary>${rowsDetail(x.future)}</details>
      </div>`,{class:"large"});
  });
  action("q-load",i=>{
    const {data:d,j}=M.items[i];Q.close();
    M.phrase=d.code.slice(j-2,j+1);M.symbol="";M.cond=-1;concordance(M);window.scrollTo(0,0);
  });
  action("lookup",id=>{
    Q.close();
    if(M.tab!=="entry"){location.hash=pathTo(id,{a:M.opt.a,t:M.opt.t});return;}
    M.id=+id;M.stage="test";M.path="history";
    if(!$('button.dict-row[data-id="'+M.id+'"]')){M.filter="";$("#dict-search").value="";$(".dict-list").innerHTML=wordRows(M);}
    history.replaceState(null,"",pathTo(id,{a:M.opt.a,t:M.opt.t}));
    renderEntry(M);window.scrollTo(0,0);
  });
  action("lex-corpus",gotoPhrase);
  action("lex-tab",tab=>{Q.close();location.hash=link("words",{tab,id:M.id,a:M.opt.a,t:M.opt.t});});
  Q.views.words=async(opt,host,valid)=>{
    const tab=modes.some(m=>m[0]===opt.tab)?opt.tab:"entry",id=W[+opt.id]?+opt.id:0;
    const examples=await S.file("examples");
    if(!valid())return;
    const s=M={host,opt,tab,valid,id,stage:"test",path:"history",sort:"id",filter:"",pair:"different",
      revealed:false,cohort:"client",index:0,...examples};
    host.innerHTML=hero(s);
    if(tab==="entry"){
      entry(s);
      Q.keys=e=>{
        const d=({ArrowUp:-1,ArrowDown:1})[e.key];
        if(d){e.preventDefault();Q.actions.lookup(clamp(s.id+d,0,31));}
      };
      return;
    }
    $("#lex-main").innerHTML=loader("正在还原 12 月的 16 个市场");
    const [c,cases]=await Promise.all([corpus(),S.file("pairs")]);
    if(!valid())return;
    Object.assign(s,{corpus:c,cases});
    if(tab==="twins"){twins(s);return;}
    const q=parse(opt.q);
    s.phrase=q.length?q:[id];s.hours=opt.period==="hour";
    s.symbol=c.assets.includes(opt.market)?opt.market:"";
    s.cond=W[+opt.cond]?+opt.cond:-1;
    concordance(s);
  };
})();
