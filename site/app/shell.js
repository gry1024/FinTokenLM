/* Navigation, keyboard shortcuts, and accessible settings. */
(() => {
  "use strict";
  const {S,D,W,ic,$,$$,action,md,pad,code,esc,tip,word,link,loader,popup,close,notify,doc,hideHint}=Q;
  const groups=[
    ["研究总览",[
      ["overview","home","研究总览"]]],
    ["预测工作台",[
      ["write","wave","行为续写"],["signal","script","单词实测"],["words","squares","行为词典","32"],["retrieve","search","情境检索"],["codec","chip","行为编码器"],["desk","split","共用风险码"],["live","radar","实时预报"]]],
    ["效果验证",[
      ["value","gain","增量检验"],["audit","checknote","前瞻核验"],["lab","stats","对照实验"],["replay","replay","冲击复盘"],["shift","clock","风险决策"],["budget","split","按需复核"]]]
  ];
  const routes=groups.flatMap(([name,pages])=>pages.map(([key,s,label,count])=>({name,key,s,label,count})));
  routes.push({name:"文档",key:"paper",s:"book",label:"研究报告"});
  function nav() {
    const side=$("#side");
    side.innerHTML=`<a href="#overview" class="brand" aria-label="QuantLLM 首页"><img src="site/mark.svg" alt=""><span>QuantLLM</span></a>
    <nav>${groups.map(([name,pages])=>`<div class="group">${name}</div>${pages.map(([key,s,label,n])=>`<a class="nav" href="#${key}${key==="value"?"?view=alphabet&g=summer":""}" data-page="${key}" aria-label="${label}">${ic(s,18)}<span>${label}</span>${n?`<span class="tag">${n}</span>`:""}</a>`).join("")}`).join("")}</nav>
    <div class="sideend"><button class="nav" data-act="guide" aria-label="使用说明">${ic("help",18)}<span>使用说明</span></button>
    <a class="nav" href="#paper" data-page="paper" aria-label="研究报告">${ic("book",17)}<span>研究报告</span><span class="tag">MD</span></a>
    <div class="paper"><span class="avatar">高</span><div><b>高润宇</b><small>2400013132</small></div></div></div>`;
    side.addEventListener("click",e=>{if(e.target.closest("a,button")) document.body.classList.remove("drawer");});
    try { document.body.classList.toggle("narrow",localStorage.getItem("ql.sidebar")==="narrow"); } catch(_){}
    document.querySelector(".skip").onclick=e=>{e.preventDefault();$("#content").focus();};
  }
  const environment=()=>location.protocol==="file:"?"本地存档":(Q.server?"本机服务":"存档浏览");
  function bar(route) {
    $("#bar").innerHTML=`<button class="btn icon quiet menu" data-act="menu" aria-label="显示菜单">${ic("menu",19)}</button>
      <button class="btn icon quiet fold" data-act="fold" aria-label="收起或展开侧栏" ${tip("收起或展开侧栏")}>${ic("fold",18)}</button>
      <div class="crumb"><span>${route.name}</span>${ic("next",13)}<strong>${route.label}</strong></div>
      <div class="right"><button class="search" data-act="search" aria-label="全局搜索">${ic("search",16)}<span>搜索</span><kbd>⌘ K</kbd></button><span class="divider"></span>
      <div class="session"><i class="dot ${Q.server?"good":"off"}"></i><span id="env">${environment()}</span><span class="session-extra"> · 北京时间</span></div><button class="tip" data-act="guide" aria-label="使用说明">${ic("help",17)}</button></div>`;
    for(const e of $$("[data-page]",$("#side"))){
      if(e.dataset.page===route.key)e.setAttribute("aria-current","page");else e.removeAttribute("aria-current");
    }
  }
  function guide(){
    popup("使用说明",`<div class="prose">
      <h3>寻找市场的共同语言</h3>
      <p>QuantLLM 围绕「金融行为表征 → 自回归情景生成 → 实时前瞻验证」构建完整闭环，从高频现货成交中学习跨市场通用的离散行为词，用于市场情景续写与风险决策评估。</p>
      <h3>第一阶段 · Financial Tokenizer（行为词学习）</h3>
      <p>每五分钟将 15 秒高频成交摘要编码为一组离散符号：<strong>I</strong> 刻画波动强度，<strong>P</strong> 刻画成交节奏，<strong>D</strong> 刻画价格位移与单跳特征，<strong>W</strong> 则基于过去一小时细节与多任务未来事件分布聚类为 32 个行为词。</p>
      <p>在 <a href="#signal" class="lnk">单词实测</a> 可拆解 10 字节紧凑报文（16 个市场各 5 位），通过位翻转评估模型对单个行为词的响应敏感度；<a class="lnk" href="#signal?view=july">四个月盲读</a> 则从 55,306 字节档案中还原 29 个市场的预报并即时重计误差。</p>
      <h3>第二阶段 · Financial Language Model（情景演化与续写）</h3>
      <p><a class="lnk" href="#write">行为续写</a> 默认打开 ATOM 的真实签发案例：点击任意五分钟格可查阅该组行为词含义，切换路径可对比同一段历史下的 384 种演化情景，点击「揭晓行情」对照目标小时的真实变化；点击「运行模型」可在浏览器 WebAssembly 中重新编码 24 小时并生成 384 条续写路径。</p>
      <p>波动门槛按标的独立设定，核对未来一小时 240 个 15 秒收益实现波动（1 基点 = 0.01%）。概率提醒门槛支持实时调节，全组统计检验采用完整概率分布。</p>
      <h3>第三阶段 · 实时预测与验证平台</h3>
      <p>在 <a href="#audit" class="lnk">前瞻核验</a> 核查目标窗口前留存的预报、签发时间与结算结果；在 <a href="#lab" class="lnk">对照实验</a> 浏览跨市场、跨年份的配对对照与多重校正结果。进一步可在 <a href="#value?view=alphabet" class="lnk">只留编号</a> 比较 11 项表征对照，在 <a href="#value?view=stack&g=summer&form=without" class="lnk">四个月复核名单</a> 调节风险决策成本，或在 <a href="#value?view=reuse" class="lnk">换个问题</a> 检验 5 位行为词的跨任务复用能力。</p>
      <h3>运行实时服务</h3>
      <p>本地存档支持离线完整浏览。如需持续采集并验证最新小时行情，请在项目根目录运行 <code>python app.py</code>，打开终端提示地址进入 <a href="#live" class="lnk">实时预报</a>。界面统一使用北京时间，研究文档时点默认 UTC。</p>
      <div class="footer">${doc("README.md","阅读全文")}</div></div>`);
  }
  function pick(title,rows,placeholder="查找交易对、行为词或功能") {
    const d=popup(title,`<div class="pick">${ic("search",18)}<input class="palette-input" type="search" placeholder="${esc(placeholder)}" autocomplete="off"></div><div class="pick-list"></div>`);
    const field=$("input",d),list=$(".pick-list",d);
    field.focus();let found,sel=0;
    const mark=()=>{Array.from(list.children).forEach((e,i)=>e.classList.toggle("focus",i===sel));list.children[sel]?.scrollIntoView({block:"nearest"});};
    const paint=()=>{
      sel=0;
      const q=field.value.trim().toUpperCase().split(/\s+/);
      found=rows.filter(r=>q.every(k=>r.text.toUpperCase().includes(k)));
      list.innerHTML=found.map(({html,href},j)=>href?`<a href="${esc(href)}" data-pick="${j}">${html}</a>`:`<button data-pick="${j}">${html}</button>`).join("")||'<div class="empty">没有匹配项</div>';
      if(found.length)mark();
    };
    field.oninput=paint;paint();
    field.onkeydown=e=>{
      if(!found.length)return;
      if(e.key==="Enter"){e.preventDefault();list.children[sel].click();}
      if(["ArrowUp","ArrowDown"].includes(e.key)){e.preventDefault();sel=(sel+(e.key==="ArrowUp"?-1:1)+found.length)%found.length;mark();}
    };
    list.onclick=e=>{
      const hit=e.target.closest("[data-pick]");if(!hit)return;
      close();found[hit.dataset.pick].select?.();
    };
  }
  Q.pick=pick;
  function search(){
    const t=+S.params().t||D.featured;
    const rows=[
      ...routes.map(({label,s,key,name})=>({text:label+name,html:ic(s,17)+label+"<span>"+name+"</span>",href:link(key)})),
      {text:"搜索全文 文档 研究 实验 结果 预先 方案 复算",html:ic("files",16)+"搜索研究文档全文<span>Markdown</span>",select:()=>Q.actions["paper-find"]()},
      ...D.assets.map(a=>({text:a+" USDT",html:ic("wave",17)+a+" / USDT<span>打开行为续写</span>",href:link("write",{a,t:D.frames[t]?t:D.featured})})),
      ...W.map(w=>({text:[code(w.id),w.title,w.summary,...w.tags].join(" "),html:word(w.id,20)+w.title+"<span>词典</span>",href:link("words",{id:w.id})})),
    ];pick("快速跳转",rows);
  }
  function fail(err){
    console.error(err);
    return `<div class="card pad stack"><h2>暂时无法打开这里</h2><p class="prose">${esc(err.message||err)}</p><div class="row wrap"><button class="btn" data-act="retry">重新读取</button><a class="lnk" href="#write">回到行为续写</a></div></div>`;
  }
  function hintAt(el){
    if(!el?.dataset?.tip||$("#pop").open)return hideHint();
    const h=$("#hint"),r=el.getBoundingClientRect();
    h.textContent=el.dataset.tip;h.hidden=false;
    const box=h.getBoundingClientRect(),pad=8;
    h.style.left=Math.round(Math.max(pad,Math.min(innerWidth-box.width-pad,r.left+r.width/2-box.width/2)))+"px";
    h.style.top=Math.round(r.top>=box.height+pad*2?r.top-box.height-pad:Math.min(innerHeight-box.height-pad,r.bottom+pad))+"px";
  }
  let generation=0,activeKey="";
  async function open(){
    close();hideHint();document.body.classList.remove("drawer");
    Q.unmount?.();Q.unmount=null;Q.keys=null;
    const opt=S.params(),route=routes.find(x=>x.key===opt.page)||routes[0];
    const current=++generation;
    Q.valid=()=>generation===current;
    const host=$("#content");
    if(route.key!==activeKey){window.scrollTo(0,0);host.innerHTML=loader();}
    bar(route);activeKey=route.key;document.title=route.label+" · QuantLLM";
    const fn=Q.views[route.key];
    try {if(!fn)throw Error("请用包含全部脚本的项目目录打开。");await fn(opt,host,Q.valid);}
    catch(err){if(generation===current)host.innerHTML=fail(err);}
  }
  Q.reload=open;
  action("dismiss",close);action("search",search);action("guide",guide);
  action("retry",open);
  action("menu",()=>document.body.classList.toggle("drawer"));
  action("menu-close",()=>document.body.classList.remove("drawer"));
  action("fold",()=>{
    document.body.classList.toggle("narrow");try{localStorage.setItem("ql.sidebar",document.body.classList.contains("narrow")?"narrow":"wide");}catch(_){}
  });
  document.addEventListener("click",async e=>{
    const d=$("#pop");if(e.target===d){
      const b=d.getBoundingClientRect();
      if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)close();
    }
    if(e.target.closest("a[href^='#']"))close();
    const el=e.target.closest("[data-act]");
    if(el&&Q.actions[el.dataset.act]){
      hideHint();try{await Q.actions[el.dataset.act](el.dataset.id,el,e);}catch(err){console.error(err);notify(err.message,true);}
    }
    else if(e.target.closest("[data-tip]"))hintAt(e.target.closest("[data-tip]"));
    else hideHint();
  });
  document.addEventListener("pointerover",e=>{if(e.pointerType!=="touch")hintAt(e.target.closest("[data-tip]"));});
  document.addEventListener("pointerout",e=>{if(e.pointerType!=="touch"&&e.target.closest("[data-tip]"))hideHint();});
  document.addEventListener("focusin",e=>{if(e.target.matches(":focus-visible"))hintAt(e.target.closest("[data-tip]"));});
  document.addEventListener("focusout",hideHint);
  window.addEventListener("scroll",hideHint,true);
  window.addEventListener("resize",hideHint);
  window.addEventListener("keydown",e=>{
    if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==="k"){e.preventDefault();search();return;}
    if(e.key==="Escape"){hideHint();document.body.classList.remove("drawer");}
    if($("#pop").open||e.defaultPrevented||e.ctrlKey||e.altKey||e.metaKey||e.target.matches("input,textarea,select,button,[contenteditable=true]")) return;
    if(e.key==="?")guide();else Q.keys?.(e);
  });
  nav();window.addEventListener("hashchange",open);open();
  if(location.protocol!=="file:") S.api("health").then(s=>{
    if(!s?.quantllm)return;
    Q.server=true;const el=$("#env");
    if(el){el.textContent=environment();el.previousElementSibling.className="dot good";}
  }).catch(()=>{});
})();
