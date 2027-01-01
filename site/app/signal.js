/* The 5-bit packet is an actual byte stream. The bit display, the independent
   receiver and the verifier decode the same payload. Reveals are separate. */
(() => {
  "use strict";
  const {S,W,$,word,code,esc,chip,ic,pad,num,pc,hm,md,sign,tone,mean,range,link,doc,action,popup,help,tip}=Q;
  const labels=["相对波动","相对成交笔数","净位移","主动净买占比","单跳集中度"];
  const starts=[0,8,13,16,19,22];
  const terms=[
    "未来每五分钟的均方根波动，除以此前一小时同口径波动。两端先加 0.1 个本地单位。与固定警戒线是两道题。",
    "未来每五分钟平均成交笔数和过去一小时均值的比。两端先加 0.2 个本地单位。",
    "未来总对数收益除以同期波动加 0.1 个本地单位。大于零对应上涨。严格检验中持平计作未上升。",
    "主动买入金额与主动卖出金额的差，除以总额加 0.1 个本地金额单位。",
    "未来最大单个 15 秒绝对收益除以同期波动加 0.1 个单位。比例高可以出现在很安静的市场。"
  ];
  const groups={
    late:["新市场 A","2025.08 – 2026.07"],first:["新市场 B","2024.08 – 2025.07"],
    transfer:["再抽样","2025.08 – 2026.07"],cohort:["同期组","2025.08 – 2026.07"],
    early:["早一年","2024.08 – 2025.07"],prior:["更早十个月","2023.10 – 2024.07"],
    blind:["12 月固定版","2026.12 · 新市场"],source:["Bybit · 同尺度","2026.12 · 币安尺度"],
    local:["Bybit · 本地尺度","2026.12 · 当地尺度"]
  };
  const models={W:"行为词 W",S:"形态聚类 S",C:"改价与速度 C",H:"波动与笔数 H",V:"新词表 V",D:"32 叶树 D",mean:"训练均值",
    F:"重训教师 F",B:"换距离 B",ratio:"相对波动专用码",count:"成交专用码"};
  const shortNames={W:"行为词",S:"形态",C:"改价与速度",H:"历史分母",mean:"训练均值"};
  const pct=(x,n=2)=>sign(x,n)+"%";
  const views=[["wire","十字节现场"],["july","四个月盲读"],["extra","追加六题"],["station","本机收发"],["swap","只换一个词"],["lab","分项成绩"]];
  const sel=(value,picked)=>String(value)===String(picked)?" selected":"";
  const options=(map,key)=>Object.entries(map).map(([k,v])=>`<option value="${k}"${sel(k,key)}>${esc(v)}</option>`).join("");
  const batchName=(t)=>"experiments/meaning/wire/ledger/packets/"+t+".w16";
  const qtype=k=>starts.findIndex(v=>v>k%22)-1;
  const desc=(s,j)=>{
    if(s.more)return s.log.questions[j];
    const v=+s.d.keys[j].split(">")[1],f=qtype(j);
    return labels[f]+" > "+(f>=3?Math.round(100*v)+"%":v+(f<2?" 倍":""));
  };
  const pickQuestion=(s,j)=>`<select aria-label="选择事件门槛" id="sig-q">${range(s.more?6:22).map(k=>`<option value="${k}"${sel(k,j)}>${esc(desc(s,k))}</option>`).join("")}</select>`;
  const names=(s,ids)=>`<select id="sig-g" aria-label="选择样本">${ids.map(k=>`<option value="${k}"${sel(k,s.g)}>${groups[k][0]} · ${groups[k][1].split(" ·")[0]}</option>`).join("")}</select>`;
  const sg=(opt)=>link("signal",opt);
  function url(s,values){return sg({...s.opt,...values,page:undefined})}
  const external=(href,name)=>`<a class="btn" target="_blank" rel="noopener" href="${href}">${ic("external",14)}${name}</a>`;
  const percent=(p)=>pc(p/10000,2);
  const compare=(obs,ref)=>100*(1-obs/ref);
  const signstyle=(n)=>Number.isFinite(n)?tone(n):"";
  const scores=(values,y)=>mean(range(3).flatMap(h=>range(5).map(i=>mean(values.slice(h*22+starts[i],h*22+starts[i+1]).map((x,k)=>(x-y[h*22+starts[i]+k])**2)))));
  function tableValue(s,r,k,i,j){
    if(s.more)return s.log.table[k][k==="mean"?0:r.codes[k][i]][j];
    return s.d.table[k][k==="mean"?0:r.codes[k][i]][44+j];
  }
  function rawValue(k,x){
    return k<2?num(x,3)+" 倍":k===2?num(x,3):pc(x,2);
  }
  function rangeValue(p,q){
    return `<span class="sig-rule"><i style="width:${100*p}%"></i>${q==null?"":`<b style="left:${100*q}%"></b>`}</span>`;
  }
  function heading(s,title,sub,side){
    return `<header class="page-head"><div><h1>${title}</h1><p>${sub}</p></div>
      <div class="row wrap">${side}</div></header>
      <div class="between wrap sig-controls"><nav class="sig-tabs">${views.map(([id,t])=>`<a href="${sg({view:id})}" ${id===s.view?'aria-current="page"':""}>${t}</a>`).join("")}</nav><div id="sig-filter"></div></div><div id="sig-station"></div>`
  }
  function bytes(row,sel){
    const bytes=row.hex.match(/../g);
    const bits=bytes.flatMap(h=>Number.parseInt(h,16).toString(2).padStart(8,"0").split(""));
    const words=range(16).map(i=>Number.parseInt(bits.slice(i*5,i*5+5).join(""),2));
    if(words.some((v,i)=>v!==row.codes.W[i]))throw Error("编号与原报文不符");
    return `<div class="sig-hex" aria-label="文件内容，按字节分区">${bytes.map((v,j)=>`<div>
      <span>${v.toUpperCase()}</span><div>${bits.slice(j*8,j*8+8).map((b,k)=>{
       const n=j*8+k,i=Math.floor(n/5);
       return `<button data-act="sig-a" data-id="${i}" tabindex="-1" aria-label="第 ${n+1} 位" class="bit-${b} ${i===sel?"sel":""}">${b}</button>`;
      }).join("")}</div></div>`).join("")}</div>`;
  }
  function extraValue(r,j,i){
    const [v1,v2,n1,n2,b1,b2]=r.raw[i];
    const line=(a,b,suffix,n)=>num(a,n)+" / "+num(b,n)+suffix;
    return j<2?line(v1,v2," bp²",1):j<4?line(n1,n2," 笔",0):line(b1,b2," 单位",2);
  }
  function absolute(s,r,i){
    const a=r.scale?.[i];
    if(!a)return "";
    const [x,y]=a,zero=x.rv===0;
    return `<div class="sig-scale"><div class="between wrap">
       <b>前一小时 → 目标小时</b>
       <button class="lnk" data-act="sig-exact" data-id="${r.t}">逐段查 ${ic("next",13)}</button></div>
       <div><span>实现波动</span><b>${num(x.rv,2)} → ${num(y.rv,2)} bp</b></div>
       <div><span>成交笔数</span><b>${num(x.trades)} → ${num(y.trades)} 笔</b></div>
       <div><span>15 秒收盘价变动</span><b>${num(x.moves)} → ${num(y.moves)} 次</b></div>
       ${zero?'<p>起点波动为零，比值含平滑项以保证数值稳定性。</p>':""}</div>`;
  }
  function pathsAtScale(row,asset){
    const [x,y]=row;
    const V=Math.max(x.rv,y.rv,1),N=Math.max(...x.counts,...y.counts,1);
    const left=n=>34+n*358;
    const px=i=>i*25.5;
    const py=v=>146-112*v/V;
    const xt=(x,y,label,color="#54647c",anchor="middle")=>`<text x="${x}" y="${y}" fill="${color}" font-size="11.5" text-anchor="${anchor}">${label}</text>`;
    const graph=([x,y]).map((v,a)=>{
      const z=left(a),col=a?"#087c70":"#415cc4";
      const line=[0,...v.cum].map((m,j)=>`${z+px(j)},${py(m)}`).join(" ");
      return `${xt(z,15,a?"目标小时   +5 至 +65 分钟":"起报前一小时",col,"start")}
       ${xt(z+px(12),15,num(v.rv,2)+" bp · "+num(v.trades)+" 笔",col,"end")}
       ${[0,1,2].map(n=>`<path d="M${z} ${py(n*V/2)} h306" stroke="#dfe4f0" stroke-dasharray="4 4"/>`+(!a?xt(z-6,py(n*V/2)+4,num(n*V/2),"#758298","end"):"")).join("")}
       <polygon points="${line} ${z+px(12)},146" fill="${col}" opacity=".07"/>
       <polyline points="${line}" fill="none" stroke="${col}" stroke-width="2.5" stroke-linejoin="round"/>
       <circle cx="${z+px(12)}" cy="${py(v.rv)}" fill="${col}" r="3.5"/>
       ${v.counts.map((n,i)=>`<rect x="${z+px(i)+3}" y="${209-49*n/N}" width="19.5" height="${49*n/N}" rx="1" fill="${col}" opacity=".57"><title>${i*5}–${i*5+5} 分钟　${n} 笔</title></rect>`).join("")}
       ${[0,3,6,9,12].map(n=>xt(z+px(n),227,n*5+"′")).join("")}`;
    }).join("");
    return `<div class="scroll"><svg style="min-width:590px;display:block;width:100%" viewBox="0 0 734 235" role="img" aria-label="${esc(asset)} 前后两小时累计波动与成交笔数">${graph}</svg></div>`;
  }
  action("sig-exact",t=>{
    const s=active,r=s.log.rounds.find(x=>x.t===+t);
    const i=s.i,row=r.scale[i],ticker=s.log.assets[i],names=s.log.assets;
    const trace=`<div class="between wrap"><b>累计波动（基点）与每五分钟成交笔数</b>
      <span class="meta">左右两段同一尺度，均从零累计</span></div>${pathsAtScale(row,ticker)}`;
    const scale=(a,b,d=2)=>num(a,d)+" → "+num(b,d);
    const chart=r.scale.map(([a,b],k)=>`<tr class="${i===k?"sig-hot":""}">
        <td><button class="lnk" data-act="sig-inspect" data-id="${k}">${esc(names[k])}</button></td>
        <td>${code(r.codes.W[k])}</td><td>${scale(a.rv,b.rv)}</td><td>${scale(a.trades,b.trades,0)}</td>
        <td>${scale(a.moves,b.moves,0)}</td><td>${sign(b.net,2)}</td><td>${num(b.peak,2)}</td></tr>`).join("");
    popup(ticker+"　"+md(r.t)+"　结算明细",trace+`<p>每段有 240 个十五秒收盘收益。单跳取绝对值最大的一格。两段之间留给准备的五分钟都没算。1 基点为 0.01%。</p>
      <div class="scroll"><table class="sig-print"><thead><tr><th>市场</th><th>词</th><th>波动 / bp</th><th>笔数</th><th>改价次数</th><th>目标净收益 / bp</th><th>最大单跳 / bp</th></tr></thead>
      <tbody>${chart}</tbody></table></div>
      <p>左边是此前一小时，右边是后续目标小时。结算行情独立存储，未装入十字节消息。行为词编码的是条件分布相似性，单个词对应一组可能的实现路径。</p>`,{class:"large"});
  });
  action("sig-inspect",i=>{Q.close();go({i})});
  function preferences(s,r,j,i){
    const k=r.codes.W[i],freq=(s.more?s.log:s.d.panels.blind).observed[k],v=tableValue(s,r,"W",i,j);
    const testIx=s.more?j:j+44;
    const win=s.open&&r.yes;
    const stat=win?`<div class="sig-outcome${s.more?" more":""}"><div><span>${s.more?"前半小时 / 后半小时":"实际"+labels[qtype(j)]}</span>
      <strong>${s.more?extraValue(r,j,i):rawValue(qtype(j),r.raw[i][qtype(j)])}</strong></div>
      <div><span>此题 Brier</span><strong>${num((v/10000-r.yes[i][j])**2,4)}</strong></div>
      ${chip(r.yes[i][j]?"发生":"未发生",r.yes[i][j]?"warn":"")}</div>`:
      `<p class="sig-muted">${r.yes?"点击「揭晓」查看该轮实测行情，统计校准效果见下方汇总评估。":"本次结果还未计入存档。"}</p>`;
    return `<aside class="card sig-tail">
      <div class="between"><h2>${s.log.assets[i]} <small>/ USDT</small></h2>
        <a href="${link("words",{id:k})}" class="lnk">看词典 ${ic("next",13)}</a></div>
      <div class="sig-lex">${word(k,26)}<div><b>${W[k].title}</b><p>${W[k].summary}</p></div></div>
      <span class="meta">${esc(desc(s,j))} ${help(s.more?s.log.descriptions[j]+"。两半涨跌门槛均为历史单位的 √6 倍。":terms[qtype(j)])}</span>
      <strong class="sig-big">${percent(v)}</strong>
      <div class="sig-rivals">${["W","C","S","H","mean"].map(a=>{
        const x=tableValue(s,r,a,i,j);
        return `<div><span>${shortNames[a]} ${a==="mean"?"":a+pad(r.codes[a][i])}</span>${rangeValue(x/10000)}<b>${percent(x)}</b></div>`
      }).join("")}</div>
      ${stat}${win?absolute(s,r,i):""}
      <div class="sig-history"><b>12 月的 ${code(k)} 准吗？</b>
      <p>16 个新市场的整点里有 ${num(freq.n)} 次。${num(freq.yes[testIx])} 次发生，占 ${freq.n?pc(freq.yes[testIx]/freq.n,2):"—"}。本轮用的是此前学好的 ${percent(v)}。</p>
      ${s.more?doc("experiments/meaning/latequery/README.md","六题的历史成绩"):`<a class="lnk" href="${url(s,{view:"lab",g:"blind",pair:"W/C",h:2,f:qtype(j)})}">看所有词的成绩 ${ic("next",13)}</a>`}</div>
    </aside>`;
  }
  function totals(s){
    const {log}=s;
    const line=(key,name)=>{const x=log[key];if(!x)return "";
      return `<tr><td>${name}</td><td>${x.rounds}</td><td>${num(x.n)}</td>${["W","C","S","H","mean"].map(k=>`<td>${num(x.scores[k],6)}</td>`).join("")}<td class="${tone(x.gains.C)}">${pct(x.gains.C)}</td></tr>`};
    return `<section class="card sig-total"><div class="cardtop"><h2>每份预报都算进去</h2>
      <div class="row wrap">${s.local?doc("docs/本机工作台.md","本机记录"):s.more?doc("experiments/meaning/extension/收报后.md","事前约定")+doc("experiments/meaning/extension/README.md","现场复算"):doc("experiments/meaning/wire/发报前.md","事前约定")+doc("experiments/meaning/wire/README.md","复算原始结果")}</div></div>
      ${log.all?`<div class="scroll"><table><thead><tr><th>一小时窗口</th><th>批次</th><th>市场记录</th><th>行为词 W</th><th>手工码 C</th><th>形态码 S</th><th>分母码 H</th><th>训练均值</th><th>W 对 C 降损</th></tr></thead>
        <tbody>${line("hours","互不重叠") + line("all","全部已到期")}</tbody></table></div>`:""}
      <div class="cardfoot wrap"><span>${s.more?"六个新问题等权":"22 个概率按五类等权"}，均方误差越低越好。相邻窗口共享 55 分钟。${s.local?"本机已发 "+log.issued+" 批，互不重叠组从最早一批起每隔至少一小时选取。":"当前实时窗口已收录 "+log.issued+" / "+log.rounds.length+" 批报文，跨期评估见多月汇总。"}</span>
      ${s.more?doc("experiments/meaning/latequery/README.md","检验更长历史"):`<a class="lnk" href="${sg({view:"lab"})}">检验更长历史 ${ic("arrow",15)}</a>`}</div></section>`;
  }
  function wire(s){
    const rows=s.log.rounds.filter(r=>r.hex);
    if(!rows.length)return [heading(s,"追加六题","新版接收端还没收到消息。",external("pocket.html","先试试新表")),""];
    const r=rows.find(v=>v.t===+s.opt.t)||rows[0];
    const j=s.q,i=s.i,asset=s.log.assets[i],k=r.codes.W[i];
    const selected=s.open&&r.yes;
    const assetGrid=s.log.assets.map((a,f)=>{
      const w=r.codes.W[f],v=tableValue(s,r,"W",f,j);
      return `<button class="sig-asset" data-act="sig-a" data-id="${f}" aria-pressed="${f===i}">
        <span class="between"><b>${esc(a)}</b>${selected?chip(r.yes[f][j]?"是":"否",r.yes[f][j]?"warn":""):""}</span>
        ${word(w,21)}<strong>${percent(v)}</strong>${rangeValue(v/10000)}</button>`;
    }).join("");
    const header=heading(s,s.more?"报文已经发出，还能追问吗？":"一份 10 字节的市场预报",s.more?"六道题没有参与训练词表。接收端多装一张 384 字节的表，不用再向发送方获取行情。":s.local?"这批数据取自本机连接的 16 个现货市场。原研究记录单独保存在十字节现场。":"每个市场只发一个词。接收端留出 5 分钟，判断随后一小时的波动和成交。",`<button class="btn" data-act="sig-dl" data-id="${r.t}">${ic("download",15)}下载 10 字节</button>
        ${external("pocket.html#"+(s.more?"new-":"batch-")+r.hex+"-"+r.t,"独立接收端")}
        <button class="btn primary" data-act="sig-show" ${r.yes?"":"disabled"}>${ic(selected?"replay":"eye",15)}${selected?"收起结果":r.yes?"揭晓行情":"尚未到期"}</button>`);
    const alternate=s.more?sg({view:"wire",t:r.t,i}):s.log.extra?.rounds.some(x=>x.hex&&x.t===r.t)?sg({view:"extra",t:r.t,i}):null;
    const sameList=r.t>=1798787100&&r.t<=1798790700&&!s.local;
    const which=j===11?"N":j===20?"J":"RV";
    const shortlist=sameList?`<a class="lnk" href="#value?view=seats&g=live&t=${r.t}&query=${which}">看当时选了哪两家 ${ic("next",13)}</a>`:`<a class="lnk" href="#value?view=seats&g=late">试着选两家 ${ic("next",13)}</a>`;
    const change=s.local?"":s.more?
        `<div class="sig-prompt"><span>${esc(s.log.descriptions[j])}${j>=4?"，涨跌分界取 √6 倍历史波动单位":""}。</span><a class="lnk" href="${alternate}">同一时刻的原题 →</a></div>`:
        `<div class="sig-prompt"><span>如果收到后才想问，哪半小时的交易更密集？</span>${alternate?`<a class="lnk" href="${alternate}">换表看这批的六道追加题 →</a>`:external("pocket.html#new-"+r.hex+"-"+r.t,"拿这批试算六道新题")}</div>`;
    return [header+`<div class="sig-content${s.more?" sig-extra":""}">
      <section class="card sig-file"><div class="cardtop"><h2>原始报文 <span class="meta">16 × 5 位</span></h2>
        <div class="row wrap"><span class="meta">截点后 ${num(r.delay/1000,1)} 秒${s.more?"追加读表":"写入"}</span>${s.local?`<button class="lnk" data-act="sig-ticket" data-id="${r.t}">原始记录 ${ic("download",13)}</button>`:doc((s.more?"experiments/meaning/extension/":"experiments/meaning/wire/ledger/")+"calls/"+r.t+".json","回执")}</div></div>
      ${bytes(r,i)}
      <div class="between wrap sig-position"><span>第 ${5*i+1} – ${5*i+5} 位　<code>${k.toString(2).padStart(5,"0")}</code>　→　<b>${asset} · ${code(k)}</b></span>
        <span>点一段二进制或一个市场，查看对应的词。</span></div>
      <div class="between wrap sig-pick"><div><b>${hm(r.t+300)} – ${hm(r.t+3900)}</b> <span class="meta">发生概率</span></div>${pickQuestion(s,j)}</div>
      <div class="sig-tiles">${assetGrid}</div>${change}
      <div class="cardfoot wrap"><span>蓝条是发生概率。${selected?"「是」表示实测超过门槛。":"各标的按发送顺序排列。"}本次共有 ${new Set(r.codes.W).size} 个不同的词。</span><div class="row wrap"><button class="lnk" data-act="sig-cost">十字节包括什么 ${ic("info",13)}</button>${s.more?'<a class="lnk" href="#value?view=reuse">什么时候该用词？</a>':shortlist}</div></div>
      </section>${preferences(s,r,j,i)}</div>${totals(s)}`,
      `<label class="row"><span class="meta">起报时间</span><select aria-label="起报时间" id="sig-time">${rows.map(v=>`<option value="${v.t}"${sel(v.t,r.t)}>${md(v.t)} · ${v.yes?"已结算":"已记录"}</option>`).join("")}</select></label>`]
  }
  function series(r,open){
    const past=r.trace.slice(0,240),future=r.trace.slice(260).map(x=>x-r.trace[259]);
    const chunks=(open?[0,260]:[0]).map(b=>[b,range(60).map(i=>Q.sum(r.lots.slice(b+i*4,b+i*4+4)))]);
    return {past,future,obs:open?[...past,...future]:past,chunks};
  }
  function trace({past,future,chunks},open,extent,peak){
    const poly=(x,z,c)=>`<polyline fill="none" stroke="${c}" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke" points="${z.map((v,j)=>(x+j)+","+(52-43*v/extent).toFixed(2)).join(" ")}"/>`;
    return `<div class="sig-trace"><svg viewBox="0 0 500 123" role="img" aria-label="15 秒累计净位移和成交笔数，蓝色为过去一小时">
      <path d="M0 8H500 M0 52H500 M0 96H500" stroke="#e4e9f1" fill="none" stroke-dasharray="4,3" />
      <path d="M240 2h20v121h-20z" fill="#e9edf4"/>
      ${poly(0,past,"#355cc0")}${open?poly(260,future,"#148374"):`<text x="380" y="45" font-size="13" fill="#677690" text-anchor="middle">后续一小时已遮住</text>`}
      ${chunks.map(([b,bins])=>{
        return bins.map((v,j)=>`<rect x="${b+j*4}" y="${123-21*v/peak}" width="3" height="${21*v/peak}" rx=".6" fill="${b?"#92c9bd":"#a4b8ed"}"/>`).join("")
      }).join("")}</svg><div class="between"><span>过去一小时</span><span>5 分钟</span><span>后一小时</span></div></div>`;
  }
  function swap(s){
    const study=s.d.swap[s.g],pair=study.pair,k=44+s.q;
    const equal=pair[0];
    const paths=pair.map(r=>series(r,s.open));
    const extent=Math.max(1,...paths.flatMap(v=>v.obs).map(Math.abs))*1.04;
    const peak=Math.max(1,...paths.flatMap(v=>v.chunks.flatMap(a=>a[1])));
    const avg=(y,p)=>mean(y.map((r,j)=>scores(p[j].raw,r.actual)));
    const a=avg(pair,pair),b=avg(pair,pair.slice().reverse());
    const total=study.matched;
    const change=compare(a,b);
    const head=heading(s,"两段行情，只把词换掉","同一个交易对，同一个月。强度、节奏、位移和两种手工码都落在同一档。",`<button class="btn" data-act="sig-cross" aria-pressed="${s.cross}">${ic("swap")}${s.cross?"恢复原词":"互换 W"}</button>
      <button class="btn primary" data-act="sig-show">${ic(s.open?"replay":"eye")}${s.open?"收起结果":"揭晓行情"}</button>`);
    return [head+`<section class="card sig-twins">
      <div class="cardtop"><div class="row wrap"><h2>${equal.market} <small>/ USDT</small></h2>
        ${[..."IPD","C","H"].map((p,i)=>`<span class="sig-fixed">${p+pad(i<3?equal.IPD[i]:equal[p])}</span>`).join("")}${help("I 为波动强度，P 为成交节奏，D 为净位移与跳动。C 看改价与成交速度，H 看历史波动与笔数。")}</div>
        <label class="row"><span class="meta">检验下一小时</span>${pickQuestion(s,s.q)}</label></div>
      <div class="sig-paired">
        ${pair.map((r,i)=>{
          const src=pair[s.cross?1-i:i],p=src.raw[k],y=r.actual[k],loss=(p-y)**2;
          return `<div class="sig-twin"><div class="between">
            <span><b>${md(r.t)}</b>　<span class="meta">${r.activity} / 240 格有成交</span></span>
            <span class="chip ${s.cross?"warn":""}">${s.cross?"取自另一条":"原编号"}　${code(src.W)}</span></div>
            ${trace(paths[i],s.open,extent,peak)}
            <div class="sig-before">${[0,1].map((n)=>!n||s.open?
              `<span>${num(r.market_stats[n],1)} bp　${num(r.market_stats[2+n])} 笔</span>`:
              "<span>待揭晓</span>").join("")}</div>
            <div class="sig-vs"><div><span>${s.cross?"换词后概率":"原词概率"}</span><strong>${pc(p,2)}</strong></div>
             <div><span>实际${labels[qtype(s.q)]}</span><b>${s.open?rawValue(qtype(s.q),r.outcome[qtype(s.q)]):"—"}</b></div>
             <div><span>${s.open?(y?"超过":"没超过"):"待揭晓"} · Brier</span><b>${s.open?num(loss,4):"—"}</b></div>
            </div>
            <div class="sig-prof"><span>22 项概率</span>
             <div>${range(22).map(j=>`<button class="${k===44+j?"sel":""}" data-act="sig-question" data-id="${j}" ${tip(desc(s,j)+"　"+pc(src.raw[44+j],2))} aria-label="${esc(desc(s,j))}"><i style="height:${1+96*src.raw[44+j]}%"></i></button>`).join("")}</div>
            </div></div>`;
        }).join("")}
      </div>
      <div class="cardfoot wrap"><span>两图共用刻度。曲线为累计净位移，振幅 ±${num(extent,0)} bp，柱高上限为每分钟 ${num(peak)} 笔。数值为每段波动和笔数。点底部的柱可换题。</span>
        <button class="lnk" data-act="sig-match">怎样配对 ${ic("info",13)}</button></div>
      </section>
      <div class="sig-comparison">
        <section class="card sig-gain"><div class="between wrap"><h2>只看这一对</h2><span class="meta">66 项 · 五类等权</span></div>
          <div class="sig-amounts">
           <div><span>原词均方误差</span><b>${s.open?num(a,6):"—"}</b></div>
           <div><span>交换后</span><b>${s.open?num(b,6):"—"}</b></div>
           <div><span>原词降损</span><b class="${s.open?tone(change):""}">${s.open?pct(change):"—"}</b></div>
          </div>
          <p>这是首个满足活跃限制且词不同的对子。${s.open?(change>0?"这一对保留原词更准。":"这一对交换后误差更低。"):"先按时间取样，再看结果。"}单对案例用于直观展示换词机理，总体显著性以右侧全部配对统计为准。</p>
        </section>
        <section class="card sig-gain"><div class="between wrap"><h2>全部 ${num(total.pairs)} 对</h2>${doc("experiments/meaning/challenge/README.md","四批结果")}</div>
          <div class="sig-amounts"><div><span>配对覆盖率</span><b>${num(total.percent_all,2)}%</b></div>
          <div><span>词不同的配对</span><b>${num(total.changed)}</b></div>
          <div><span>原词降损</span><b class="${tone(study.scores.all)}">${pct(study.scores.all)}</b></div></div>
          <p>本表展示控制其他分量后的换词干预检验结果，完整配对集（含同词对照）均纳入计分。词号预测含义在当月词表内对齐。${doc("experiments/meaning/challenge/换词设计.md","方法")}</p>
        </section>
      </div>`,names(s,["transfer","cohort","early","prior"])]
  }
  function heat(s,d,k,b){
    const vals=d.metrics[k].grid.map((r,h)=>r.map((v,i)=>compare(v,d.metrics[b].grid[h][i])));
    const cell=(v,h,i,label)=>{
      const a=.065+Math.min(.2,.02*Math.abs(v)),sel=s.h===h&&s.f===i;
      return `<button data-act="sig-cell" data-id="${h}-${i}" aria-pressed="${sel}" style="background:rgba(${v>=0?"16,139,108":"203,78,20"},${a})" class="${tone(v)}" aria-label="${label}">${pct(v)}</button>`;
    };
    return `<div class="sig-heat"><span></span>${[5,15,60].map(n=>`<span>${n} 分钟</span>`).join("")}
      ${labels.map((n,i)=>`<b>${n} ${help(terms[i])}</b>${vals.map((v,h)=>cell(v[i],h,i,n+[5,15,60][h]+"分钟")).join("")}`).join("")}
      <b>五类等权</b>${[5,15,60].map((n,h)=>cell(d.pairs[k+"/"+b][n].percent,h,5,"五类等权"+n+"分钟")).join("")}</div>`
  }
  function evidence(s){
    const d=s.d.panels[s.g],pair=d.pairs[s.opt.pair]?s.opt.pair:"W/C";
    const p=d.pairs[pair], [k,b]=pair.split("/"),hz=[5,15,60][s.h],q=p[hz];
    const path=groups[s.g][1];
    const title=heading(s,"同样五位，能多读出什么？","每个整点只看最后一个编号。先选样本与对手，再看分数来自哪些问题。",`<button class="btn" data-act="sig-how">${ic("help")}如何计分</button>
      <a class="btn" href="#lab">${ic("stats")}看 24 小时序列</a>`);
    const isNew=["first","late"].includes(s.g),isBy=["local","source"].includes(s.g);
    const folder=isNew?"experiments/meaning/revision/":isBy?"experiments/meaning/exchange/":"experiments/meaning/";
    const csv=folder+(isNew?"results/report.csv":isBy?"windows.csv":"windows.csv");
    const stat=s.f===5?q.percent:compare(d.metrics[k].grid[s.h][s.f],d.metrics[b].grid[s.h][s.f]);
    const tasks=range(22).filter(j=>s.f===5||qtype(j)===s.f).map(j=>{
      const ix=j+22*s.h,v=d.metrics[k].by_event[ix],r=d.metrics[b].by_event[ix],a=compare(v,r);
      return `<tr><td>${esc(desc(s,j))}</td><td>${pc(d.events[ix]/d.n,1)}</td><td>${num(v,5)}</td><td>${num(r,5)}</td><td class="${tone(a)}">${pct(a)}</td></tr>`;
    }).join("");
    const label=s.f===5?"五类等权":labels[s.f];
    const brief=h=>`<div><span>${h==="all"?"三个时间窗":h==="60_no_jump"?"长窗去掉单跳":"长窗，22 题"}</span><b class="${tone(p[h].percent)}">${pct(p[h].percent)}</b>
      <small>[${p[h].ci.map(x=>num(x,2)).join(", ")}]</small></div>`;
    const joint=isNew&&s.d.joint[pair+":"+hz];
    return [title+`<section class="card sig-study"><div class="cardtop">
      <h2>${models[k]} <small>对</small> ${models[b]}</h2><select aria-label="选择对照" id="sig-combo">
       ${Object.keys(d.pairs).map(v=>`<option value="${v}"${sel(v,pair)}>${v.split("/").map(j=>models[j]).join(" 对 ")}</option>`).join("")}
      </select></div>
      <div class="sig-matrix">
      <div class="sig-summary"><div class="meta">${groups[s.g][0]}　·　${path}　·　${num(d.n)} 个市场小时</div>
       <div class="sig-amounts">${["all","60","60_no_jump"].map(brief).join("")}</div>
       ${heat(s,d,k,b)}
       <div class="between wrap sig-note"><span>青色误差降低，棕色增加。点任一格拆开。</span>${doc(folder+"README.md","实验记录")}</div></div>
      <div class="sig-break"><div class="between wrap"><h3>${hz} 分钟　·　${label}</h3><b class="${tone(stat)}">${pct(stat)}</b></div>
       <p>${s.h===2?"先等 5 分钟，再观察一小时。":"从当前截点开始，未给系统留反应时间。"}${s.f===5?"图中五类各占 20%。":terms[s.f]}</p>
       <div class="scroll"><table><thead><tr><th>事件</th><th>发生率</th><th>${k}</th><th>${b==="mean"?"均值":b}</th><th>降损</th></tr></thead><tbody>${tasks}</tbody></table></div>
       <p>${models[k]} 对 ${models[b]}，${hz} 分钟五类等权时，${q.assets} 个市场里 ${q.wins} 个改善。${joint?"两批的整窗分数按十项校正，p = "+num(joint.holm,5)+"。":""}</p>
       <div class="sig-duration">${q.monthly.length>1?q.monthly.map((v,i)=>`<div ${tip(d.months[i]+"　"+pct(v))} tabindex="0"><i style="height:${Math.abs(v)/Math.max(...q.monthly.map(Math.abs),.001)*48}%;${v>=0?"bottom":"top"}:50%" class="${tone(v)}"></i><span>${d.months[i].slice(-2)}</span></div>`).join(""):""}</div>
       <p>${q.monthly.length>1?"各月五类等权的降损，按 UTC 月排列。":"当前视图为单月样本，跨期持续性验证见多月汇总。"}</p></div></div>
      <div class="cardfoot wrap"><span>相对 Brier 降幅。括号为同一小时全部市场一起抽取、七天为块的 95% 配对区间。分题明细用于归因拆解。</span>
        ${doc(csv,"原始表格")}</div></section>
      <div class="sig-note">${isNew?"新市场的编号每月重学，原词与新词分别训练读表。":isBy?"Bybit 只换输入场所，沿用币安已有的表和词。标的是同一批币。":"该组市场提供多周期对照基准。平盘、笔数恰相等按严格口径复核。"} 5 位指编号。训练均值不发任何消息。${doc("experiments/meaning/ties/README.md","平盘复核")}</div>`,
     names(s,Object.keys(groups).filter(g=>s.d.panels[g]))]
  }
  let active;
  function paintLocal(s){
    const box=$("#sig-station");
    if(!box)return;
    const l=s.log||{};
    box.innerHTML=`<section class="card sig-local between wrap">
      <div><h3>${l.busy?"正在接收"+(l.target?" "+hm(l.target)+" 的行情":""):"本机实时取数"}</h3>
      <p class="meta">${esc(l.note||l.message||"按下按钮制作一批新报文，使用最近闭合的一小时行情。")}</p></div>
      <div class="row wrap">${doc("docs/本机工作台.md","怎样运行")}<button class="btn primary" data-act="sig-send" ${l.busy?"disabled":""}>${ic("radar")}${l.busy?"正在取数":"发一批新预报"}</button></div>
      </section>`
  }
  function blank(s,offline){
    return [heading(s,"本机收发十字节","接收币安 16 个现货市场的公开成交，等结果到期，再核对每一个预报。",external("pocket.html","独立接收端"))+
     `<section class="card sig-gain"><h2>${offline?"在本机打开行情服务":"从这台电脑发出第一批"}</h2>
      ${offline?`<p>离线文件可以查看全部原报文。需要获取此刻的市场，请在项目目录运行 <code>python app.py</code>，再打开 <a class="lnk" href="http://127.0.0.1:8196/#signal?view=station">本机收发</a>。</p>`:
       `<p>16 个交易对各传五位。交易所时间进入目标窗口之前，程序会把输入、报文、对照和起报时间保存在本机。取数时限不足时等下一次收盘。65 分钟到期后读取结局。</p>`}
       <p>文件可拖入单独的 pocket.html。关闭浏览器不影响本机程序，退出服务后重启可以补读结局。</p>
       <div class="row wrap" style="margin-top:15px"><a class="btn" href="#signal">先看已保存的一批</a>${doc("docs/本机工作台.md","操作说明")}</div>
      </section>`,""]
  }
  function localView(s,host,valid){
    let fingerprint=null;
    const tick=async()=>{
      if(!valid())return;
      try{
        const d=await S.api("batches");if(!valid())return;
        s.log=d;
        const fp=[d.issued,d.all?.rounds,d.rounds[0]?.t].join("-");
        if(fp!==fingerprint){
          const [a,b]=d.issued?wire(s):blank(s,false);
          mount(host,a,b);
          fingerprint=fp;
        }
        paintLocal(s);
      }catch(e){
        if(!valid())return;
        const [a,b]=blank(s,true);mount(host,a,b);fingerprint=null;
      }
      if(valid()&&location.protocol!=="file:")s.timer=setTimeout(tick,s.log?.busy?2800:10500);
    };
    s.tick=tick;
    Q.unmount=()=>clearTimeout(s.timer);
    return tick();
  }
  function mount(host,content,tools){
    host.innerHTML=`<div class="sig">${content}</div>`;
    $("#sig-filter").innerHTML=tools;
    for(const [id,key] of [["q","q"],["time","t"],["g","g"],["combo","pair"]]){
      const e=$("#sig-"+id);if(e)e.onchange=()=>go({[key]:e.value});
    }
  }
  const go=opt=>{location.hash=url(active,opt)};
  const validInt=(x,max,init)=>Number.isInteger(+x)&&+x>=0&&+x<=max?+x:init;
  Q.views.signal=async(opt,host,valid)=>{
    const [d,log]=await Promise.all([S.file("signal"),S.file("wire")]);if(!valid())return;
    const view=views.some(([k])=>k===opt.view)?opt.view:"wire";
    const def=view==="lab"&&d.panels.late?"late":"transfer";
    const scope=view==="swap"?d.swap:d.panels;
    const g=Object.hasOwn(scope,opt.g)?opt.g:def;
    const s=active={d,log,opt,view,g,open:opt.show==="1",cross:opt.cross==="1",q:validInt(opt.q,21,view==="swap"?4:3),i:validInt(opt.i,15,10),
      h:validInt(opt.h,2,2),f:validInt(opt.f,5,0)};
    if(view==="july")return Q.july(s,host,valid,heading);
    if(view==="extra"){s.more=true;s.q=validInt(opt.q,5,0);s.log=log.extra||{rounds:[]};return mount(host,...wire(s))}
    if(view==="station"){s.local=true;return localView(s,host,valid)}
    mount(host,...({wire,swap,lab:evidence})[view](s));
  };
  action("sig-send",async(_,button)=>{
    const s=active;button.disabled=true;
    try{
      await S.api("batch",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
      if(s!==active)return;
      clearTimeout(s.timer);
      if(s.opt.t!=null||s.opt.show!=null)go({t:null,show:null});
      else await s.tick();
    }catch(e){button.disabled=false;throw e}
  });
  action("sig-ticket",async t=>{const item=await S.api("packet?t="+t);S.download("batch-"+t+".json",JSON.stringify(item),"application/json")});
  action("sig-dl",t=>{
    const row=active.log.rounds.find(x=>x.t===+t);
    QPacket.download(Uint8Array.from(row.hex.match(/../g),b=>parseInt(b,16)),t+".w16");
  });
  action("sig-cross",()=>go({cross:active.cross?null:1}));
  action("sig-show",()=>go({show:active.open?null:1}));
  action("sig-a",i=>go({i}));
  action("sig-question",q=>go({q}));
  action("sig-cell",id=>{const [h,f]=id.split("-");go({h,f})});
  action("sig-how",()=>popup("读懂分项成绩",`<div class="prose">
    <h3>同一个交易对、同一个截点</h3>
    <p>每个候选按约定的历史单位编码，接收者用同样的 32 行表查概率。枚举全部门槛时，一张表有 32 × 66 个数。配对比较实际标签上的均方误差，降损等于 1 减候选误差除以对照误差。先平均误差再做比值。</p>
    <h3>每个编号说了什么</h3>
    <p>W 把后续概率相似的历史放在一起，S 只按历史形态聚类。C 用改价格数分八档，再按最近成交速度分四档。H 直接编码计算相对波动和笔数时用到的两个历史分母。V 沿用 32 类，把训练和聚类的权重改为验收权重，并显式计算几项速度。D 是同样输入学出的一棵 32 叶树。</p>
    <p>从过去一小时的完整历史，只保留最后一个编号。新市场 A 和 B 的月度接收表用复核后的训练标签。时间窗内各类等权，各类内各个门槛等权。这些概率可以同时发生。${doc("experiments/meaning/README.md","看完整实验")}</p>
  </div>`));
  action("sig-match",()=>popup("这一对是怎样找到的",`<div class="prose">
   <p>同市场、同月、I、P、D 和手工 C、H 五项完全相同，按时间顺序一对一匹配，相隔至少 24 小时。匹配前不看 W，也不看结局。</p>
   <p>展示的是这批市场中，双方成交活跃、价格常变且 W 不同的第一对。点「互换 W」后，只保留加词版的表、完整的原始结局和其余输入。因为两者其余输入一样，整组概率也恰好互换。</p>
   <p>每对可能跨日，用到配对中的晚期编号。该干预操作用于机理归因与表征验证。换词前后看全体平均，可以检验词是否贴合实际发生的那一段。与专用手工码的横向对比见分项成绩。单词编号每月重学，不套用 9 月词典的中文名。</p>
   ${doc("experiments/meaning/challenge/换词设计.md","原始设计")}
  </div>`));
  action("sig-cost",()=>popup("双方先约定了什么",`<div class="prose">
   <p>预先约定 16 个币种的顺序、时刻和词典版本。每个 W 是一个从 0 到 31 的整数，恰好 5 位。按最高位在前连续写入，16 × 5 = 80 位，正好 10 字节。文件没有日期、行情或真实结果。</p>
   <p>接收端事先保存了 32 × 66 × 2 = 4,224 字节的概率表。发送 16 × 22 个同精度的概率需要 704 字节，另两种手工码也只占 10 字节。文件长度不包含网络头、约定和训练。${doc("experiments/meaning/cost/README.md","计算与传输开销")}</p>
   <p>下载原始文件，再双击根目录的 pocket.html 拖进去，或者直接点独立接收端。两种方式用的是相同的 80 位。</p>
  </div>`));
})();
