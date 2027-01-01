/* One view for the producer, binary contract, and private, offline receiver.
 * The historical challenge does not open its outcome file until '揭晓'. */
(()=>{
  "use strict";
  const {S,D,W,$,$$,ic,esc,pad,num,pc,sign,bp,pp,stamp,hm,md,word,code,glyph,help,tip,chip,popup,notify,link,action,
    segment,loader,range,mean,clamp,prices,hues}=Q;
  const P=QPacket,N=288,terms=["波动强度","成交节奏","移动方向","行为词"],bits=["I","P","D","W"];
  let state,unmount;
  const book=new Map();
  function live(s){return s===state&&s.valid();}
  const bytesName=(q,hasW=true)=>q.asset+"-"+q.t+(hasW?".qlm":".qli");
  function controls(s){
    const {type,a,t,streams}=s;
    const archive=type==="month",manual=type==="file";
    const markets=archive?Object.keys(streams.markets):D.assets;
    const times=archive?null:Q.origins;
    const bound=archive?[streams.start,streams.end]:[times[0],times.at(-1)];
    const caption=archive?"12 月样本外检验":manual?"本地文件":"前瞻存档";
    const form=manual?
      `<div class="file-loader">
        <label class="btn" for="source-file">${ic("files",15)}选择 15 秒 CSV 或行为文件</label>
        <input type="file" id="source-file" accept=".csv,.qlm,.qli" hidden>
        <div class="row"><span class="meta">CSV 尺度</span><select id="csv-unit" aria-label="使用哪个市场的已知尺度">${Object.keys(s.units).map(v=>`<option ${v===s.csvAsset?"selected":""}>${v}</option>`).join("")}</select></div>
        <a download href="samples/ATOM.csv" class="lnk">${ic("download",14)}下载 ATOM 样例</a></div>`:
      `<div class="codec-picker"><select id="mkt-select" aria-label="选择市场">${markets.map(v=>`<option value="${v}" ${v===a?"selected":""}>${v} / USDT</option>`).join("")}</select>
        <div class="time-stepper"><button class="btn icon small" data-act="codec-step" data-id="-1" aria-label="前一个时间" ${t<=bound[0]?"disabled":""}>${ic("prev",15)}</button>
        ${archive?`<input type="datetime-local" class="input" id="archive-hour" step="300" min="${stamp(bound[0]).slice(0,16).replace(" ","T")}" max="${stamp(bound[1]).slice(0,16).replace(" ","T")}" value="${stamp(t).slice(0,16).replace(" ","T")}" aria-label="选择北京时间的整点">`:
          `<button data-act="record-list" class="time-caption">${md(t)}${ic("down",14)}</button>`}
        <button class="btn icon small" data-act="codec-step" data-id="1" aria-label="后一个时间" ${t>=bound[1]?"disabled":""}>${ic("next",15)}</button></div>
        ${archive?`<button class="btn quiet small" data-act="random-hour">${ic("swap",14)}随机选题</button>`:""}</div>`;
    return `<div class="page-head"><div><h1>行为编码器</h1><p>把一天的成交历史交给另一台电脑，让它只靠 288 组符号续写。</p></div>
      <div class="row wrap"><a href="reader.html" class="btn" target="_blank" rel="noopener">${ic("external",16)}打开独立接收端</a>
      <a class="btn dark" href="reader.html" download="QuantLLM-Reader.html">${ic("download",15)}下载单文件版</a></div></div>
      <div class="codec-line">
        ${segment([["saved","前瞻存档"],["month","自选历史时点"],["file","我的文件"]],type,"codec-tab")}
        ${form}
      </div>
      ${archive?`<div class="month-scale"><div class="row"><span class="meta">${md(bound[0])}</span><input aria-label="月份时间轴" id="month-scale" type="range" step="300" min="${streams.start}" max="${streams.end}" value="${t}"><span class="meta">${md(bound[1])}</span></div>
        <div class="between wrap"><span class="meta">16 个留出市场 × 8,317 个时点。随机选题取整点，也可拖到任意五分钟截止点。</span>
          <a href="samples/december/${a}.qlm.gz" download class="lnk">${ic("download",14)}下载 ${a} 30 天存档</a></div></div>`:""}
      <div id="codec-work">${manual?chooseFile():loader("正在重算 "+a)}</div>`;
  }
  function chooseFile(){
    return `<div class="drop-file" data-act="open-file">${ic("files",31)}
      <h2>把文件拖到这里</h2><span class="meta">.qlm　·　.qli　·　.csv</span>
      <button class="btn primary" data-act="open-file">浏览文件</button>
      </div>
      <div class="card pad prose">
        <h3>从行情生成词</h3><p>使用连续的 25 小时收盘数据。第一小时用来计算特征，后 24 小时输出 288 个词。每行 15 秒，起点用 UTC 秒，金额是 USDT，净买额为主动买入额减主动卖出额。CSV 使用上面所选市场的历史量纲，不会用新文件反推尺度。</p>
        <pre>${QCSV.header}</pre>
        <h3>从文件继续预测</h3><p>也可导入已导出的行为文件。若文件仅含强度、节奏和方向，接收端会使用专门训练的去词模型。点击 <a class="lnk" download href="samples/ATOM.qlm">ATOM.qlm</a> 即可取一份样例。</p>
        <p>${Q.doc("docs/行为文件.md","列定义、逐笔转换和命令行用法")}</p>
      </div>`;
  }
  function rig(s){
    const v=s.data.packet,forecast=s.data.forecast;
    const {tokens,asset,t,u}=v,isWord=!!forecast.arms.word;
    const {word:w,base}=forecast.arms;
    const result=w||base, compare=s.probe;
    const curves=compare?(Object.keys(forecast.arms).flatMap(k=>compare.arms[k].curve.map((x,j)=>Math.abs(x-forecast.arms[k].curve[j])))):null;
    const visible=s.actual!=null;
    const rv=result.val.map(row=>Math.sqrt(row.slice(1).reduce((z,r)=>z+r[0]**2,0))*u[0]).sort((a,b)=>a-b);
    const line=D.gate*u[0];
    const voice=rv.filter(x=>x>line).length;
    const start=stamp(t-86400).slice(5,16).replace("-","/"),end=md(t);
    const p=result.p;
    const endCaption=s.type==="month"?"按 12 月历史重算":s.type==="saved"?"按原签发输入重算":"本机数据";
    const upload=compare?`<span class="pulse">从 ${s.fileName?"15 秒 CSV":"闭合行情"} 编出</span>`:"";
    const nbytes=s.bytes.byteLength;
    return `<div class="codec-layout">
      <section class="card transmitter">
        <div class="between"><h2>${esc(asset)} <span class="meta">/ USDT</span></h2>${chip(compare?"编码端":"已编码", "tint")}</div>
        <p class="meta">${start}　至　${end}　北京时间</p>
        <div class="packet-number"><b>${nbytes}</b><span>字节</span><span class="meta">${s.fileName?esc(s.fileName):"24 小时 · "+tokens[0].length+" 个分量"}</span></div>
        <div class="payload">${[[64,"head"],[216,"i"],[144,"p"],[144,"d"],...(isWord?[[180,"w"]]:[])].map(([n,k])=>`<div class="part-${k}" style="flex:${n}">${k==="head"?"头":k.toUpperCase()}<small>${n}</small></div>`).join("")}</div>
        <p>文件头占 64 字节。${isWord?"每组 19 位，其中行为词用了 5 位，一天多占 180 字节。":"每组只传三项，共 14 位。接收端无法补出原来的 W。"}</p>
        <div class="row wrap">
          <button class="btn primary" data-act="save-packet">${ic("download",15)}下载 .${isWord?"qlm":"qli"}</button>
          ${isWord?`<button class="btn" data-act="save-packet" data-id="base">只传前三项</button>`:""}
          <button class="btn quiet" data-act="packet-bits" aria-label="查看原始字节">${ic("files",15)}字节</button>
        </div>
      </section>
      <section class="card receiver">
        <div class="between"><h2>只读行为文件</h2>${chip("独立线程 · "+num(forecast.ms)+" ms","good")}</div>
        <p class="meta">${hm(t+300)} – ${hm(t+3900)}　波动超过 ${bp(line,2)}</p>
        <div class="packet-probs">
          <div><span>${isWord?"加词 W":"去词版"}</span><b>${pc(p,3)}</b></div>
          ${isWord?`<div><span>去词重训</span><b>${pc(base.p,3)}</b></div>`:""}
          <div><span>续写越线</span><b>${voice} <small>/ 384</small></b></div>
        </div>
        <p>${compare?`输入端直接计算和接收端重算，波动分布的最大差异为 <b>${Math.max(...curves).toExponential(1)}</b>。`:`只输入历史符号和截止时间。384 条路径的波动中位数为 <b>${bp(Q.quantile(rv,.5),2)}</b>。`}</p>
        <div class="row wrap">
          ${s.type!=="file"?`<button class="btn ${visible?"":"primary"}" data-act="score-codec" ${s.type==="saved"&&!D.answer[t]?"disabled":""}>${ic(visible?"hide":"eye",15)}${visible?"收起结果":s.type==="saved"&&!D.answer[t]?"待结算":"揭晓实际波动"}</button>`:""}
          <button class="btn" data-act="packet-json">${ic("download",14)}导出预测</button>
        </div>
      </section>
      </div>
      ${visible?settled(s):""}
      <section class="card packet-grid">
        <div class="cardtop"><div class="row wrap"><h2>一天的词序</h2><span class="meta">每列 1 小时　·　每格 5 分钟</span></div>
        ${isWord?segment([["W","行为词"],["I","强度"],["P","节奏"],["D","方向"]],s.channel,"channel"):
           segment([["I","强度"],["P","节奏"],["D","方向"]],s.channel,"channel")}</div>
        <div class="atlas" id="atlas">${matrix(s)}</div>
        <div id="bit-inspector">${bitsRow(s)}</div>
      </section>
      <div class="cardfoot packet-footer">
        <span>${endCaption}。文件不含价格、真实答案或预测概率。接收端需另装共用模型。</span>
        <div class="row wrap"><button class="lnk" data-act="packet-cost">到底省多少 ${ic("next",13)}</button>${Q.doc("docs/行为文件.md","格式说明")}</div>
      </div>`;
  }
  function matrix(s){
    const {tokens,t}=s.data.packet,k=bits.indexOf(s.channel);
    const cell=tokens.map((r,j)=>{
      const c=r[k],style=k===3?"background:color-mix(in srgb, var(--ink) 80%, white)":`background:color-mix(in srgb,#3654ce ${13+85*c/(P.caps[k]-1)}%,white)`;
      const h=k===3?hues(c):"";
      const label=hm(t+(j+1-N)*300)+"  "+(k===3?code(c)+" "+W[c].title:s.channel+c);
      return `<button class="cell ${h}" data-act="pick-cell" data-id="${j}" aria-pressed="${j===s.pos}" aria-label="${label}" ${tip(label)} style="${style}"></button>`;
    }).join("");
    return `<div class="atlas-map">${cell}</div><div class="atlas-labels">${range(8).map(j=>`<span>${hm(t-86400+j*10800)}</span>`).join("")}</div>`;
  }
  function bitsRow(s){
    const {packet:v}=s.data,{tokens,t}=v,j=s.pos,r=tokens[j],id=r[3];
    return `<div class="bits-wrap">
      <div><div class="row"><span class="meta">${md(t+(j+1-N)*300)}　·　第 ${j+1} 组</span></div>
      <div class="row wrap bit-name">${id==null?"三分量输入":`${word(id)}<a class="lnk" href="${link("words",{id})}">${W[id].title} ${ic("next",14)}</a>`}${s.probe?.trace?`<button class="lnk" data-act="csv-why">看分词过程</button>`:""}</div></div>
      <div class="bitfields">${r.map((z,k)=>`<div><div class="bithead">${terms[k]} <b>${bits[k]}${pad(z)}</b></div><div class="bitrack">${P.bin(z,k).split("").map(x=>`<i class="b${x}">${x}</i>`).join("")}</div></div>`).join("")}</div>
      </div>`;
  }
  function settled(s){
    const z=s.actual,gate=D.gate*s.data.packet.u[0],yes=z.rv>gate,{word:w,base:b}=s.data.forecast.arms,d=(b.p-yes)**2-(w.p-yes)**2;
    return `<div class="card settled-clip">
      <div><div class="row wrap"><b>${yes?"实际越线":"实际未越线"}</b> ${bp(z.rv,2)} <span class="meta">/ ${bp(gate,2)}</span></div>
      <p>这一次加词版的 Brier 为 ${num((w.p-yes)**2,5)}，去词版为 ${num((b.p-yes)**2,5)}，${d>0?"加词":"去词"}更接近结果。${z.p==null?"该时点用于探索，完整计分只用整点。":"两版重算与存档的最大概率差 "+Math.max(Math.abs(w.p-z.p),Math.abs(b.p-z.base)).toExponential(1)+"。"}</p></div>
      <a class="lnk nobr" href="${s.type==="month"?link("lab",{group:"blind"}):link("write",{a:s.a,t:s.t,show:1})}">${s.type==="month"?"对照完整 12 月":"查看原始预报"} ${ic("next",14)}</a>
    </div>`;
  }
  function paint(s){
    if(!live(s))return;
    $("#codec-work").innerHTML=rig(s);
    const panel=$("#atlas");
    panel.onkeydown=e=>{
      const off={ArrowUp:-1,ArrowDown:1,ArrowLeft:-12,ArrowRight:12}[e.key];if(!off)return;
      const j=clamp(s.pos+off,0,287);e.preventDefault();Q.actions["pick-cell"](j);$$(".cell",panel)[j].focus();
    };
  }
  function showError(s,error){
    if(live(s))$("#codec-work").innerHTML=`<div class="callout warn">${esc(error.message)}</div>${s.type==="file"?chooseFile():""}`;
  }
  async function evaluate(s,input,bytes=null){
    let probe=null;
    if(input){
      probe=await S.run(input,{arms:["word","base"],draws:0,trace:true});
      bytes=P.pack({asset:s.a,t:input.t,u:input.u,tokens:probe.context});
    }else if(!globalThis.QModel)await S.file("model");
    const data=await P.receive(bytes,QModel);
    if(!live(s))return;
    Object.assign(s,{data,bytes,probe,actual:null,channel:data.packet.format==="QLM1"?"W":"I",pos:287});
    paint(s);
  }
  async function fileSource(s,file){
    if(!file||!live(s))return;
    const now=state={...s,fileName:file.name};
    $("#codec-work").innerHTML=loader("只在本机计算");
    try{
      if(/\.csv$/i.test(file.name)){
        now.a=now.csvAsset;const input=QCSV.read(await file.text(),now.units[now.a]);
        await evaluate(now,input);
      }else await evaluate(now,null,new Uint8Array(await file.arrayBuffer()));
    }catch(err){showError(now,err);}
  }
  const navigate=(type,t,a)=>{const dest=link("codec",{type,t,a});if(location.hash===dest)Q.reload();else location.hash=dest;};
  action("codec-tab",type=>navigate(type));
  action("open-file",()=>$("#source-file").click());
  action("record-list",()=>{
    const {a}=state;
    Q.pick("起报时点",Q.origins.slice().reverse().map(t=>({text:stamp(t),html:ic("clock",15)+stamp(t).slice(0,16)+"<span>"+(D.answer[t]?"已结算":"待结算")+"</span>",select:()=>navigate("saved",t,a)})),"按日期或时分查找");
  });
  action("codec-step",v=>{
    const {type,t,a}=state;const j=Q.origins.indexOf(t);
    navigate(type,type==="saved"?Q.origins[j+(+v)]:t+300*v,a);
  });
  action("random-hour",()=>{
    const {streams}=state;
    const a=Object.keys(streams.markets)[Math.floor(Math.random()*16)],t=streams.start+3600*Math.floor(Math.random()*(1+(streams.end-streams.start)/3600));
    navigate("month",t,a);
  });
  action("score-codec",async()=>{
    const s=state,{type,t,a}=s;
    if(s.actual){s.actual=null;paint(s);return;}
    if(type==="saved"){
      const i=D.assets.indexOf(a);
      s.actual={rv:D.answer[t].rv[i],p:D.frames[t].p.word[i],base:D.frames[t].p.base[i]};
    }else{
      if(t%3600){
        const d=await S.file("corpus"),j=d.assets.indexOf(a),r=(t-d.start)/300;
        s.actual={rv:S.row(d.level,j,r,r+1)[0]*D.gate*d.units[j][0]};
        paint(s);return;
      }
      const book=await S.file("scores"),i=book.t.indexOf(t),row=book.rows[a];
      s.actual={rv:row.rv[i],p:row.predictions[i][0],base:row.predictions[i][1]};
    }
    paint(s);
  });
  action("save-packet",v=>{
    const p=state.data.packet,useW=p.format==="QLM1"&&v!=="base";
    P.download(P.pack(p,useW),bytesName(p,useW));
  });
  action("packet-json",()=>{
    const x=state.data;
    S.download(x.packet.asset+"-"+x.packet.t+"-reader.json",JSON.stringify(x),"application/json");
  });
  action("packet-bits",()=>{
    const {bytes}=state,fmt=n=>n.toString(16).padStart(4,"0");
    popup("逐字节检查",`<p>前 64 字节为文件头，从 0040 开始是连续分量。行首是十六进制偏移。</p>
    <div class="hex">${range(Math.ceil(bytes.length/16)).map(j=>`<div class="${j<4?"metadata":""}"><b>${fmt(j*16)}</b>　${P.hex(bytes.slice(j*16,(j+1)*16)).match(/../g).join(" ")}</div>`).join("")}</div>`);
  });
  action("csv-why",()=>{
    const s=state, packet=s.data.packet;
    return Q.explain({asset:packet.asset,t:packet.t,j:s.pos,recorded:packet.tokens[s.pos][3],probe:s.probe,valid:()=>live(s)});
  });
  action("channel",name=>{state.channel=name;paint(state);});
  action("pick-cell",id=>{
    const old=$(".cell[aria-pressed=true]");if(old)old.setAttribute("aria-pressed","false");
    state.pos=+id;$(".cell[data-id='"+id+"']").setAttribute("aria-pressed","true");
    $("#bit-inspector").innerHTML=bitsRow(state);
  });
  action("packet-cost",()=>{
    popup("省下的是回放空间",`<div class="prose"><p>取 12 月 16 个交易对的 480 个完整市场日，沿时间打包后整月 gzip，再折成日均字节。只保存整点概率最省，但不能改变时点或继续生成。</p>
      <div class="receipt-list">${[["24 个整点的加词预报",99],["三分量 I、P、D",442],["再加行为词 W",635],["一分钟开高低收",2284],["可重建连续模型的五分钟成交块",6901],["直接存连续特征和尺度",28941]].map(([k,x])=>`<div><span>${k}</span><b>${num(x)} B</b></div>`).join("")}</div>
      <p>行为文件以极低存储成本完整保留了离散金融语言模型推理所需的全部状态序列，适合大规模历史归档与跨端轻量复现（原始逐笔明细与连续模型参数由独立存储层管理）。</p>
      ${Q.doc("experiments/storage/README.md","查看开销与时延原表")}</div>`);
  });
  Q.views.codec=async(opt,host,valid)=>{
    const type=["file","month"].includes(opt.type)?opt.type:"saved";
    const streams=type==="month"?await S.file("streams"):null,units=await S.file("units");
    if(!valid())return;
    const names=streams?Object.keys(streams.markets):D.assets;
    const a=names.includes(opt.a)?opt.a:streams?"INJ":"ATOM";
    const chosen=+opt.t;
    const t=streams?(chosen%300===0&&chosen>=streams.start&&chosen<=streams.end?chosen:Date.UTC(2026,11,15,12)/1000):D.frames[chosen]?chosen:D.featured;
    const s=state={type,host,valid,a,t,streams,units,csvAsset:"ATOM"};
    host.innerHTML=controls(s);
    const controller=new AbortController(),signal=controller.signal;
    Q.unmount=()=>controller.abort();
    if(type==="file"){
      $("#source-file").onchange=e=>{const f=e.target.files[0];e.target.value="";fileSource(state,f);};
      $("#csv-unit").onchange=e=>{state.csvAsset=e.target.value;$("#codec-work").innerHTML=chooseFile();};
      host.addEventListener("dragover",e=>{e.preventDefault();},{signal});
      host.addEventListener("drop",e=>{e.preventDefault();fileSource(state,e.dataTransfer.files[0]);},{signal});
      return;
    }
    $("#mkt-select").onchange=e=>navigate(type,t,e.target.value);
    if(streams){
      $("#month-scale").oninput=e=>{$("#archive-hour").value=stamp(e.target.value).slice(0,16).replace(" ","T");};
      $("#month-scale").onchange=e=>navigate(type,e.target.value,a);
      $("#archive-hour").onchange=e=>{
        const n=Date.parse(e.target.value+"+08:00")/1000;
        if(!Number.isFinite(n)||n%300||n<streams.start||n>streams.end){
          e.target.value=stamp(t).slice(0,16).replace(" ","T");notify("请选择本段内的五分钟边界");return;
        }
        navigate(type,n,a);
      };
    }
    try{
      if(streams){
        if(!book.has(a))book.set(a,await P.archive(P.from64(streams.markets[a])));
        await evaluate(s,null,book.get(a).window(t));
      }else await evaluate(s,await S.history(t,D.assets.indexOf(a)));
    }catch(err){showError(s,err);}
  };
})();
