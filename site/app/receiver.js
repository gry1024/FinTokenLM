/* This entry point ships in one HTML file with no archive and no sender. */
(()=>{
  "use strict";
  const by=id=>document.getElementById(id),file=by("file"),load=by("load"),error=by("error"),drop=by("drop"),show=by("report");
  const format=n=>Number(n).toFixed(1),pct=(v,n=2)=>(100*v).toFixed(n)+"%";
  const stamp=t=>new Date((+t+28800)*1000).toISOString().slice(0,16).replace("T"," ");
  const pad=n=>String(n).padStart(2,"0");
  const q=(a,k)=>{const n=(a.length-1)*k;return a[Math.floor(n)]+(a[Math.ceil(n)]-a[Math.floor(n)])*(n%1);};
  let month,waiting=false,generation=0;
  async function consume(bytes){
    const n=++generation;
    show.hidden=true;by("busy").hidden=false;by("error").hidden=true;
    try{
      const {packet,forecast}=await QPacket.receive(bytes,QModel);
      if(n!==generation)return;
      display(packet,forecast);by("welcome").hidden=true;show.hidden=false;
    }catch(e){error.textContent=e.message;error.hidden=false;}
    finally{if(n===generation)by("busy").hidden=true;}
  }
  function setTime(t,preview=false){
    const at=Math.max(month.start,Math.min(+t,month.end));
    const control=by("m-range");control.value=String(at);
    by("m-at").textContent=stamp(at);
    by("m-prev").disabled=at<=month.start;
    by("m-next").disabled=at>=month.end;
    if(preview){generation++;show.hidden=true;by("busy").hidden=false;return;}
    return consume(month.window(at));
  }
  function loadMonth(m){
    month=m;
    by("window").hidden=false;by("welcome").hidden=true;
    const slider=by("m-range");
    slider.min=m.start;slider.max=m.end;
    by("m-caption").textContent=m.asset+" · "+m.n+" 天行为存档";
    by("m-first").textContent=stamp(m.start);
    by("m-last").textContent=stamp(m.end);
    slider.oninput=()=>setTime(slider.value,true);slider.onchange=()=>setTime(slider.value);
    by("m-prev").onclick=()=>setTime(+slider.value-3600);by("m-next").onclick=()=>setTime(+slider.value+3600);
    by("m-save").onclick=()=>QPacket.download(month.window(+slider.value),month.asset+"-"+slider.value+".qlm");
    return setTime(m.start);
  }
  async function read(f){
    if(!f||waiting)return;
    generation++;error.hidden=true;waiting=true;by("window").hidden=true;month=null;
    show.hidden=true;drop.hidden=false;by("welcome").hidden=false;
    load.disabled=true;load.textContent="本地计算中…";
    try{
      const bytes=new Uint8Array(await f.arrayBuffer());
      if(bytes[0]===31&&bytes[1]===139)await loadMonth(await QPacket.archive(bytes));
      else await consume(bytes);
    }catch(e){error.textContent=e.message;error.hidden=false;}
    finally{file.value="";load.disabled=false;waiting=false;load.textContent="选择行为文件";}
  }
  function display(packet,f){
    const a=f.arms.word||f.arms.base,hasW=!!f.arms.word;
    const {asset,t,tokens,u}=packet;
    const paths=a.val.map(row=>{
      let v=0,r=0;return row.slice(1).map(([vol,ret])=>[Math.sqrt(v+=(vol*u[0])**2),r+=ret*u[0]]);
    });
    const rv=paths.map(a=>a[11][0]).sort((x,y)=>x-y),ret=paths.map(a=>a[11][1]).sort((x,y)=>x-y);
    const line=u[0]*QModel.gate;
    const label=hasW?"I · P · D · W":"I · P · D";
    const tail=tokens[287];
    const item=(r,j)=>hasW?`<div class="sym" title="${stamp(t-3300+j*300)} · ${r.join('/')}"><b>W${pad(r[3])}</b><span>${ShortWords[r[3]]}</span></div>`:
      `<div class="sym"><b>I${r[0]}</b><span>P${r[1]} D${r[2]}</span></div>`;
    const bars=Array.from({length:32},()=>0),max=Math.max(Math.max(...rv),line*1.05);
    rv.forEach(v=>bars[Math.min(31,Math.floor(32*v/max))]++);
    const count=rv.filter(v=>v>line).length;
    const result=a.p;
    show.innerHTML=`<div class="heading compact">
        <div><div class="kicker">${packet.format}　·　${hasW?"748":"568"} B　·　${label}</div>
        <h1>${asset} <span>/ USDT</span></h1><p>截止 ${stamp(t)}　北京时间</p></div>
        <div class="ctl"><button id="save">下载计算结果</button><button class="main" id="again">换一份文件</button></div>
      </div>
      <section class="card answer">
        <div class="decision"><div class="label">波动越过 ${line.toFixed(2)} bp 的概率</div><div class="large">${pct(result,3)}</div>
        <p>${hasW?`同一份文件只读 I、P、D 为 <b>${pct(f.arms.base.p,3)}</b>。`:"文件只传了 I、P、D 三个分量。"}</p>
        <p>预测时段 ${stamp(t+300).slice(11)} 至 ${stamp(t+3900).slice(11)}。起报后留出五分钟计算时间。</p></div>
        <div class="distribution"><div class="label">384 次续写的小时波动</div>
        <div class="bars">${bars.map((n,j)=>`<i title="${format(j*max/32)}–${format((j+1)*max/32)} bp，${n} 条" class="${j*max/32>line?"high":""}" style="height:${100*n/Math.max(...bars)}%"></i>`).join("")}<em style="left:${line/max*100}%"></em></div>
        <div class="scale"><span>0 bp</span><span>中位 ${format(q(rv,.5))} bp</span><span>${format(max)} bp</span></div>
        <p>${count} 条越线，占 <b>${pct(count/384,1)}</b>。上涨占 <b>${pct(ret.filter(v=>v>1e-5*u[0]).length/384,1)}</b>。</p></div>
      </section>
      <section class="card words"><h2>读到的最后一小时</h2><div class="row">${tokens.slice(-12).map(item).join("")}</div>
      <p>最后一组　I${tail[0]} · P${tail[1]} · D${tail[2]}${hasW?" · W"+pad(tail[3])+"　"+WordNames[tail[3]]:""}</p>
      <details><summary>查看全部 288 组</summary><div class="raw">${tokens.map((r,j)=>`<div>${stamp(t+(j-287)*300)}　${r.map((x,k)=>"IPDW"[k]+pad(x)).join("  ")}</div>`).join("")}</div></details></section>
      <p class="fine">用时 ${Math.round(f.ms)} ms，含三个种子的模型读出和续写，不含文件加载。文件只传历史分量与时钟、尺度等元数据。直接预测和随机续写使用两种不同的读法。已按固定随机数位置重算，浮点差异偶尔会改变采样。此页未读取研究存档。</p>`;
    by("again").onclick=()=>file.click();
    by("save").onclick=()=>{
      const bytes=new TextEncoder().encode(JSON.stringify({input:packet,forecast:f}));
      QPacket.download(bytes,asset+"-"+t+"-reader.json");
    };
  }
  by("load").onclick=()=>file.click();
  file.onchange=()=>read(file.files[0]);
  document.ondragover=e=>{e.preventDefault();drop.classList.add("over");};
  document.ondragleave=()=>drop.classList.remove("over");
  document.ondrop=e=>{e.preventDefault();drop.classList.remove("over");read(e.dataTransfer.files[0]);};
})();
