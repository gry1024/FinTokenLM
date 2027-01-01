/* Plain local components shared by the offline archive and the workstation. */
(() => {
  "use strict";
  const S = QStudio, D = QData.catalog, V = QData.vocab, W = V.words;
  const icons = {
    gain:"M3 19h18M5 15l4-5 4 3 7-9m-5 0h5v5M5 5v5m-2.5-2.5h5",
    wave:"M2 12h2m3-6v12m5-16v20m5-16v12m3-6h2",
    script:"M4 6h12M4 11h8M4 16h6M17 9v12m-5-6h10M14 12l6 6m-6 0 6-6",
    squares:"M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
    files:"M5 3h11v14H5zM9 21h11V7M8 7h5m-5 3h5m-5 3h3",
    fingerprint:"M5 20c2-3 2-4 2-8a5 5 0 0 1 10 0c0 5-1 7-2 9m-6 0c2-3 2-6 2-9m9 6c2-9-1-16-8-16C6 2 3 6 3 13",
    globe:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M3 12h18M12 3c5 4 5 14 0 18-5-4-5-14 0-18Z",
    radar:"M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0M8 8a6 6 0 0 0 0 8m8 0a6 6 0 0 0 0-8M5 5a10 10 0 0 0 0 14m14 0a10 10 0 0 0 0-14",
    split:"M3 7h3c6 0 6 10 12 10h3m-4-4 4 4-4 4M3 17h3c6 0 6-10 12-10h3m-4-4 4 4-4 4",
    replay:"M4 4v5h5M4 9a8.5 8.5 0 1 1-.1 6M12 7v5l4 2",
    table:"M3 4h18v16H3zm0 5h18M3 14h18M9 9v11m6-11v11",
    stats:"M4 19V5M4 19h17M9 15v-4m5 4V5m5 10V8",
    search:"M17 10a7 7 0 1 0-14 0 7 7 0 1 0 14 0m-2 5 6 6",
    book:"M12 6c-3-2-6-2-10-2v15c3-1 7-1 10 1 3-2 7-2 10-1V4c-4 0-7 0-10 2zm0 0v14",
    mail:"M3 5h18v14H3zM3 6l9 7 9-7",
    prev:"m14.5 6-6 6 6 6",next:"m9 6 6 6-6 6",down:"m6 9 6 6 6-6",up:"m6 15 6-6 6 6",
    more:"M4 12h1m6 0h1m6 0h1",arrow:"M4 12h16m-6-6 6 6-6 6",external:"M7 17 17 7M7 7h10v10",
    start:"M6 4v16l13-8Z",stop:"M6 5h12v14H6z",play:"M8 6v12l10-6Z",
    unlock:"M5 11h14v10H5zm3-1V7a4 4 0 0 1 8 0m-4 8v2",
    upload:"M12 16V3m-5 5 5-5 5 5M5 14v6h14v-6",
    download:"M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4",
    close:"M6 6l12 12m0-12L6 18",ok:"m4 12 5 5L20 6",plus:"M5 12h14m-7-7v14",
    menu:"M4 6h16M4 12h16M4 18h16",
    slider:"M3 7h6m4 0h8M3 17h11m4 0h3M9 4v6m9 4v6",
    clock:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2",
    calendar:"M4 5h16v15H4zm4-2v4m8-4v4M4 10h16",
    info:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5m0-9v.1",
    help:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M9.3 9a2.8 2.8 0 1 1 4 2.6c-1 .4-1.3 1-1.3 1.8m0 3.3v.1",
    eye:"M2 12c5-9 15-9 20 0-5 9-15 9-20 0ZM15 12a3 3 0 1 0-6 0 3 3 0 1 0 6 0",
    hide:"M3 3l18 18M9 6c5-2 11 2 13 6l-3 4M5 8l-3 4c3 5 9 7 13 6",
    refresh:"M20 4v5h-5m5 0A8.5 8.5 0 1 0 20 15",
    swap:"M3 8h17m-4-4 4 4-4 4M21 16H4m4-4-4 4 4 4",
    checknote:"M8 4h11v16H5V4h3m0-1h8v4H8zM9 13l2 2 4-4",
    receipt:"M5 3h14v18l-4-2-3 2-3-2-4 2ZM9 8h6m-6 4h4",
    sort:"M7 5v14m-4-4 4 4 4-4m6 4V5m-4 4 4-4 4 4",
    fold:"M3 4h18v16H3zm6 0v16m8-11-3 3 3 3",
    dot:"M15 12a3 3 0 1 0-6 0 3 3 0 1 0 6 0",
    cut:"M3 5v14m4-9v4m5-11v18m5-11v4m4-9v14",
    target:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0M12 12h.1",
    home:"M3 12l9-9 9 9M5 10v11h5v-7h4v7h5V10",
    panel:"M3 4h18v16H3zM15 4v16M6 9h6m-6 4h4",
    bolt:"M13 2 4 14h7l-1 8 10-12h-8Z",
    copy:"M8 8h12v13H8zM4 16V4h12",
    lab:"M9 3h6m-5 0v7L4 19q-1 2 1 2h14q2 0 1-2l-6-9V3m-7 12h10",
    new:"M12 4v16M4 12h16",
    bell:"M4 18h16l-2-4v-4a6 6 0 0 0-12 0v4zM10 21h4M12 3V2",
    chip:"M5 5h14v14H5zM9 9h6v6H9zM2 9h3m-3 6h3m14 0h3m-3-6h3M9 2v3m6-3v3m0 14v3m-6-3v3",
  };
  const $=(s,p=document)=>p.querySelector(s);
  const $$=(s,p=document)=>Array.from(p.querySelectorAll(s));
  const esc=s=>String(s??"").replace(/[&<>"']/g,k=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[k]));
  const ic=(name,n=16)=>`<svg aria-hidden="true" class="ic" width="${n}" height="${n}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[name]||icons.dot}"/></svg>`;
  const pad=x=>String(x).padStart(2,"0");
  const stamp=(t,z=8)=>new Date(1000*(+t+3600*z)).toISOString().slice(0,19).replace("T"," ");
  const hm=t=>stamp(t).slice(11,16);
  const md=t=>stamp(t).slice(5,16).replace("-","/");
  const num=(x,n=0)=>x==null||!isFinite(x)?"—":Number(x).toLocaleString("en-US",{minimumFractionDigits:n,maximumFractionDigits:n});
  const sign=(x,n=1)=>x==null?"—":(x>0?"+":"")+num(x,n);
  const pc=(x,n=1)=>x==null?"—":num(100*x,n)+"%";
  const pp=(x,n=1)=>x==null?"—":sign(100*x,n)+" 个百分点";
  const bp=(x,n=1)=>num(x,n)+" bp";
  const sum=a=>a.reduce((s,x)=>s+x,0);
  const mean=a=>a.length?sum(a)/a.length:null;
  const quantile=(a,q)=>{const t=(a.length-1)*q,j=Math.floor(t);return a[j]+(t-j)*((a[j+1]??a[j])-a[j]);};
  const clamp=(x,l,h)=>Math.min(h,Math.max(l,x));
  const range=n=>Array.from({length:n},(_,i)=>i);
  const tone=x=>x>0?"pos":x<0?"neg":"";
  const code=id=>"W"+pad(id);
  const prices=x=> x>0? num(x,Math.max(2,4-Math.floor(Math.log10(x)))):"—";
  const hues=id=>{
    const a=W[id].medians;
    return a.level>1?"amber":a.body<-.25?"clay":a.body>.35?"teal":a.active<.4?"slate":a.pace<.79?"indigo":"blue";
  };
  const captions="降温 集中 回落 往返 放缓 转静 偏卖 间歇 大额 卖多 缩量 偏买 下行 震荡 断续 急跌 大单 微升 走低 跳动 成批 抛售 上行 微涨 清淡 单跳 走强 急涨 沉寂 拉升 低波 极静".split(" ");
  const glyph=(id,size=30)=>`<svg width="${size}" height="${size*.72}" class="glyph" viewBox="0 0 33 24" aria-hidden="true">${W[id].glyph.map((s,j)=>{
    const h=4+Math.round(s/31*17);return `<rect x="${j*4.8+.5}" y="${12-h/2}" rx="1.4" width="3.1" height="${h}" fill="currentColor"/>`;
  }).join("")}</svg>`;
  const word=(id,size=27)=>`<span class="wmark ${hues(id)}">${glyph(id,size)}${code(id)}</span>`;
  const help=s=>`<button type="button" class="tip" data-tip="${esc(s)}" aria-label="${esc(s)}">${ic("info",14)}</button>`;
  const tip=s=>` data-tip="${esc(s)}"`;
  const chip=(label,color="")=>`<span class="chip ${color}">${label}</span>`;
  const segment=(items,val,act,label="切换视图")=>`<div class="segment" role="group" aria-label="${label}">${items.map(([k,text])=>`<button data-act="${act}" data-id="${esc(k)}" aria-pressed="${k==val}">${text}</button>`).join("")}</div>`;
  function popup(title,body,opts={}) {
    const dialog=$("#pop");
    dialog.className=opts.class||"";
    dialog.setAttribute("aria-label",title);
    dialog.innerHTML=`<div class="dlg-head"><h2>${title}</h2><button class="btn icon quiet" data-act="dismiss" aria-label="关闭">${ic("close",19)}</button></div><div class="dlg-body">${body}</div>`;
    if(!dialog.open) dialog.showModal();
    $(".dlg-body",dialog).scrollTop=0;
    Q.hideHint?.();
    return dialog;
  }
  const close=()=>$("#pop").close();
  function notify(message,bad=false) {
    const e=document.createElement("div");
    e.className="note-toast"+(bad?" bad":"");
    e.textContent=message;$("#notices").append(e);
    setTimeout(()=>e.remove(),bad?6800:3300);
  }
  const loader=(label="读取数据")=>`<div class="loading"><span class="spin"></span>${label}</div>`;
  const action=(name,fn)=>Q.actions[name]=fn;
  const hideHint=()=>$("#hint").hidden=true;
  const doc=(path,label)=>{
    const [file,section]=path.split("#");
    const url=file.endsWith(".md")?S.route("paper",{file,section}):path;
    return `<a class="lnk" href="${esc(url)}" target="_blank" rel="noopener">${label}${ic("external",13)}</a>`;
  };
  const instruments={word:"加行为词 W",base:"去词重训",candle:"分钟 K 线",raw:"连续成交",raw_word:"连续成交 + W",soft:"量化前的向量",shape:"历史形态词",ar:"逐词续写",control:"去词续写",up:"上涨概率"};
  const armHelp={word:"过去 24 小时的强度、节奏、方向与 32 个行为词。",base:"删除 W 后单独训练。只读强度 I、节奏 P 和方向 D。",raw:"以 64 个连续量保留成交细节，也是算 W 的输入。",raw_word:"64 个连续量附上同源的行为词 W。",candle:"由一分钟开高低收、笔数、成交额和主动买入额算出 64 个连续特征。",soft:"在强度、节奏、方向之外给出编码器的连续输出。",shape:"改按历史形态相似性聚类，同样用 5 位。"};
  function blendReadout(p) {
    const w=(3*p.raw+p.word)/4, b=(3*p.raw+p.base)/4;
    return `<div class="blend-readout"><div class="between"><b>连续模型占 ¾，另外 ¼ 给谁？</b>
      <a class="lnk" href="#lab?tab=quarter">对照实验 ${ic("next",13)}</a></div>
      <div class="blend-numbers"><div>给加词模型 <strong>${pc(w,2)}</strong></div><div>给去词模型 <strong>${pc(b,2)}</strong></div></div>
      <div class="meta">这两项由原概率即时计算，原始回执记录的是单模型。</div></div>`;
  }
  const Q=globalThis.Q={blendReadout,S,D,V,W,$,$$,esc,ic,pad,stamp,hm,md,num,sign,pc,pp,bp,sum,mean,quantile,clamp,range,tone,code,prices,hues,glyph,captions,word,help,tip,chip,segment,popup,close,notify,loader,action,doc,instruments,armHelp,hideHint,views:{},actions:{},settings:{cut:20},cache:{},link:S.route};
})();
