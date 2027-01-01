/* Use the same Q22 reader and archived bytes as season.html. The outcome file loads on reveal. */
(() => {
  "use strict";
  const {S,md,hm,pad,pc,num,sign,tone,link,doc,range,ic}=Q;
  const models={W:"行为词",C:"手工码",V:"改训词",D:"监督树",S:"历史形态",H:"历史水平"};
  const select=(list,key)=>list.map(([v,label])=>`<option value="${v}"${String(v)===String(key)?" selected":""}>${label}</option>`).join("");
  const idx=(v,n,d)=>Number.isInteger(+v)&&+v>=0&&+v<n?+v:d;
  const gain=(x,b)=>100*(1-x/b);
  const tag=(x)=>`<b class="${tone(x)}">${sign(x,2)}%</b>`;
  Q.july=async(s,host,valid,heading)=>{
    const {opt,open}=s, d=await S.file("july");
    if(!valid())return;
    const b=Object.hasOwn(models,opt.vs)&&opt.vs!=="W"?opt.vs:"C";
    const arms=["W",b], pair=arms.map(k=>Q22.open(d.files[k]));
    const h=pair[0],i=idx(opt.a,h.series.length,0),u=h.series[i],j=idx(opt.q,22,4);
    const step=idx(opt.step,u.n,0),t=h.hours[step],row=u.begin+step;
    const path=diff=>link("signal",{view:"july",a:i,vs:b,q:j,step,show:open?1:undefined,...diff});
    const p=(a,row)=>a.table[a.words[row]][j];
    const yes=open?Q22.actual((await S.file("july-check")).answers,h):null;
    if(!valid())return;
    const y=open?(yes[row]>>j)&1:null;
    const info=open?pair.map(a=>Q22.score(a,yes)):null;
    const sub=open?pair.map(a=>Q22.score(a,yes,u.begin,u.begin+u.n)):null;
    const earlier=Math.max(0,Math.min(u.n-12,step-5));
    const first=i===0&&step===0&&j===4;
    const dates=h.meta.months.map(([ts,n],z)=>[h.hours.indexOf(ts),8+z+" 月"]).filter(([x])=>x<u.n);
    const zero=path({a:0,q:4,step:0,vs:"C",show:undefined});
    const sky=heading(s,"四个月盲读","7 月词典保持不变，换到接下来四个月的 29 个市场。",
      `<a class="btn" href="season.html" target="_blank" rel="noopener">${ic("external",14)}独立接收端</a>
       <a class="btn primary" href="${path({show:open?undefined:1})}">${open?"收起结局":"揭晓并重算"}</a>`);
    const compare=(a,index)=>{
      const k=arms[index],v=p(a,row),w=a.words[row];
      return `<div class="jy-forecast"><span><span class="jy-word">${k}${pad(w)}</span> ${models[k]}</span>
        <strong>${pc(v,2)}</strong><span class="jy-bar"><i style="width:${100*v}%"></i></span>
        <span>${open?"本题误差 "+num((v-y)**2,4):"编号 "+w.toString(2).padStart(5,"0")}</span></div>`;
    };
    const stats=(title,a,c,places=6)=>`<tr><td>${title}</td><td>${num(a,places)}</td><td>${num(c,places)}</td><td>${tag(gain(a,c))}</td></tr>`;
    const answer=open?`<div class="jy-answer">
        <div class="between wrap"><h2>整份档案的误差</h2><span class="meta">${num(h.n)} 小时 × 22 题</span></div>
        <div class="jy-summary"><small>行为词与${models[b]}相比</small>
        <strong>${tag(gain(info[0].score,info[1].score))}</strong><span> Brier 降幅</span></div>
        <table><thead><tr><th>检验范围</th><th>W</th><th>${b}</th><th>降幅</th></tr></thead><tbody>
        ${stats("五类平均",info[0].score,info[1].score)}
        ${Q22.labels.map((name,k)=>stats(name,info[0].fam[k],info[1].fam[k])).join("")}
        ${stats("所选一题",info[0].by[j],info[1].by[j])}
        ${stats(u.asset+" 全部题",sub[0].score,sub[1].score)}</tbody></table>
        <p>每道题用概率与结局之差的平方。在每个类别内平均，再给五类相同权重。正号表示 W 误差较小，负号表示对手更准。</p></div>`:
      `<div class="jy-answer"><div class="between wrap"><h2>手里只有预测档</h2><span class="meta">Q22 · ${h.w} 位</span></div>
        <div class="jy-summary"><small>每份文件的大小</small><strong>${num(h.file.length)} <small>字节</small></strong></div>
        <div class="jy-size"><i style="width:${100*h.end/h.file.length}%"></i><i style="width:${100*(h.payload-h.end)/h.file.length}%"></i><i></i></div>
        <dl>${[["按时间排好的五位编号",h.file.length-h.payload],["32 行 × 22 项概率",h.payload-h.end],["名单、日期和题目",h.end]].map(([label,n])=>`<div><dt>${label}</dt><dd>${num(n)} B</dd></div>`).join("")}</dl>
        <p>收件人拿到档案时还不知道结局。先任选一个时点，让两种编号回答同一道题。点「揭晓并重算」后，这里才会加载真实记录，重新计算 84,796 个市场小时的成绩。</p>
        <a class="lnk" href="${zero}">回到第一道分歧题 ${ic("next",13)}</a></div>`;
    host.innerHTML=`<div class="sig jy">${sky}
      <div class="jy-columns"><article class="card jy-entry">
       <div class="between wrap"><h2>${u.asset} <small>/ USDT</small></h2><span class="meta">2026/${md(t)} 起报 · 检验 ${hm(t+300)} – ${hm(t+3900)}</span></div>
       <div class="jy-tools">
        <select aria-label="交易对" data-jy="a">${select(h.series.map((r,k)=>[k,r.asset]),i)}</select>
        <select aria-label="问题" data-jy="q">${select(range(22).map(k=>[k,Q22.task(h.meta,k)]),j)}</select>
        <select aria-label="对照编码" data-jy="vs">${select(Object.entries(models).slice(1).map(([k,v])=>[k,"对比 "+v]),b)}</select></div>
       <div class="jy-read">${pair.map(compare).join("")}</div>
       <div class="jy-note">${open?`<b>${y?"实际发生":"未发生"}</b>　${first?"相对波动为 1.404 倍，超过 1.3 倍。":`整批这一题共发生 ${num(info[0].total[j])} 次。`}`:
          (first&&b==="C"?"如果概率达到 20% 就要查，W 会暂缓，C 会提醒。":"先记下你会怎么选，再揭晓真值。")}</div>
       <div class="between wrap"><h3>前后 12 个整点</h3><span class="meta">选择一个编号回到该时刻</span></div>
       <div class="jy-strip">${range(12).map(z=>{const n=earlier+z;return `<a href="${path({step:n})}" ${n===step?'aria-current="true"':""} title="${md(h.hours[n])}"><small>${hm(h.hours[n]).slice(0,2)}</small><b>${pad(h.words[u.begin+n])}</b><span>${pc(p(h,u.begin+n),0)}</span></a>`}).join("")}</div>
       <input aria-label="选择市场小时" type="range" min="0" max="${u.n-1}" value="${step}" data-jy="step">
       <div class="between wrap jy-months">${dates.map(([z,label])=>`<a class="lnk" href="${path({step:z})}">${label}起点</a>`).join("")}<span class="meta">${num(step+1)} / ${num(u.n)}</span></div>
       <p>历史留出。编号每小时取一次，区间从五分钟后开始。保留同一张 7 月词表，编号含义与实时工作台分开。</p>
       </article><aside class="card">${answer}</aside></div>
       <div class="between wrap jy-foot"><div class="row wrap">${arms.map(k=>`<a href="experiments/meaning/transfer/mail/${k}.q22" download class="lnk">↓ ${k}.q22</a>`).join("")}<a class="lnk" download href="experiments/meaning/transfer/mail/market.y22">↓ 真实结局</a></div>
       ${doc("experiments/meaning/transfer/README.md","看抽样与配对区间")}</div></div>`;
    host.querySelectorAll("[data-jy]").forEach(el=>el.onchange=()=>{location.hash=path({[el.dataset.jy]:el.value})});
  };
})();
