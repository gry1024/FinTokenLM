/* Compare the plotted pointwise bands with the timestamped outcomes, in-browser. */
(()=>{
  "use strict";
  const {D,S,$,bp,num,pc,hm,md,stamp,tip,esc,ic,range,aggregate,link,popup,chip,segment,action}=Q;
  const dates=Object.keys(D.frames).map(Number).filter(t=>D.answer[t]&&t%3600===0).sort((a,b)=>a-b);
  let ready,view;
  const title="逐点覆盖和整段覆盖";
  function inspect(t,a,seq,key,mode){
    const u=D.units[a][0];
    const actual=aggregate(mode==="vol"?seq.actual.rv:seq.actual.returns,mode).slice(1);
    const line=seq[key+"_ar_"+mode+"_q"].map((q,j)=>{
      const lo=q[0]*u,mid=q[3]*u,hi=q[6]*u;
      return {lo,mid,hi,t:t+300*(2+j),y:actual[j],out:actual[j]>hi?1:actual[j]<lo?-1:0};
    });
    const count=line.filter(x=>x.out!==0).length,j=line.findIndex(x=>x.out);
    const kind=line.at(-1).out?"end":count?"earlier":"ok";
    return {t,a,asset:D.assets[a],line,count,kind,j};
  }
  async function read(){
    const output={};
    for(const t of dates){
      const frames=await S.file("session/"+Math.floor(t/3600));
      for(const mode of ["vol","price"]){
        for(const key of ["word","base"]){
          const rows=output[mode+key]??=[];
          for(let i=0;i<D.assets.length;i++)rows.push(inspect(t,i,S.unwrap(frames[t],i),key,mode));
        }
      }
    }
    return output;
  }
  function inspectTable(s){
    const r=s.rows[s.row];
    if(!r)return "";
    const off=r.j===-1?null:r.line[r.j];
    const message=off?`${hm(off.t)} 首次${off.out>0?"超过上界":"低于下界"}，实测 ${bp(off.y,2)}，${off.out>0?"上":"下"}界 ${bp(off.out>0?off.hi:off.lo,2)}。`:"十二个检查点都落在区间内。";
    const dest=link("write",{a:r.asset,t:r.t,mode:s.mode,show:1});
    return `<div class="between wrap ev-header">
      <h3>${r.asset}　${md(r.t)} 起报</h3>
      <a href="${dest}" class="lnk">看加词模型的原始图 ${ic("next",13)}</a></div>
      <p>${message}${off&&r.kind==="earlier"?"最后一个检查点已回到带内。":""}</p>
      <div class="scroll"><table class="ev-table"><thead><tr><th>北京时间</th><th>P05</th><th>中位数</th><th>P95</th><th>真实值</th><th>位置</th></tr></thead>
        <tbody>${r.line.map(x=>`<tr class="${x.out?"ev-off":""}"><td>${hm(x.t)}</td><td>${num(x.lo,2)}</td><td>${num(x.mid,2)}</td><td>${num(x.hi,2)}</td><td><b>${num(x.y,2)}</b></td>
         <td>${x.out>0?"高于上界":x.out<0?"低于下界":"带内"}</td></tr>`).join("")}</tbody></table></div>`;
  }
  function paint(){
    const s=view,n=D.assets.length;
    s.rows=s.data[s.mode+s.key];
    const rows=s.rows,l=rows.length;
    const inEnd=rows.filter(x=>x.kind!=="end").length;
    const inAll=rows.filter(x=>x.kind==="ok").length;
    const above=rows.filter(x=>x.line[11].out===1).length;
    const titleMode=s.mode==="vol"?"累计实现波动":"累计对数收益";
    const types={ok:"全程在带内",earlier:"中途出带，终点已回",end:"终点仍在带外"};
    const group=(label,count)=>`<div><span>${label}</span><strong>${pc(count/l,1)}</strong><small>${count} / ${l}</small></div>`;
    const labels=dates.map((t,i)=>`<b>${md(t).slice(0,5)}<small>${hm(t)}</small></b>`).join("");
    const grid=D.assets.map((a,i)=>`<strong>${a}</strong>`+dates.map((t,j)=>{
      const idx=j*n+i,r=rows[idx],txt=a+" · "+md(t)+"　"+types[r.kind]+"，"+r.count+" 个点在带外";
      return `<button class="ev-cell ${r.kind}" data-act="ev-pick" data-id="${idx}" aria-label="${esc(txt)}" aria-pressed="${idx===s.row}" ${tip(txt)}>${r.count||"·"}</button>`;
    }).join("")).join("");
    $("#ev-content").innerHTML=`<div class="between wrap">
     ${segment([["vol","波动"],["price","收益"]],s.mode,"ev-mode","检查哪个量")}
     ${segment([["word","加词 W"],["base","去词重训"]],s.key,"ev-key","检查哪个模型")}
     <button class="lnk" data-act="ev-export">导出逐点数据 ${ic("download",14)}</button>
    </div>
    <p>起报后先留五分钟，每隔五分钟核对一次${titleMode}（基点）。每次都用该时点 384 条续写的 5% 和 95% 分位。十二个点分别取范围，整条路径未必都落在里边。</p>
    <div class="ev-stats">${group("终点在带内",inEnd)}${group("十二个点都在带内",inAll)}${group("中途出带，终点已回",inEnd-inAll)}${group("终点高于上界",above)}</div>
    <div class="ev-split">
      <div><div class="between wrap ev-header"><h3>点格子查一小时</h3><span>数字为出带点数</span></div>
       <div class="ev-grid" style="--n:${dates.length}"><span></span>${labels}${grid}</div>
       <div class="ev-key">${Object.entries(types).map(([id,k])=>`<span><i class="${id}"></i>${k}</span>`).join("")}</div>
      </div><div id="ev-steps">${inspectTable(s)}</div>
    </div>
    <p>按原始签发和真实结局计算。整点计划 ${D.main_plan} 次，实际完成 ${dates.length} 次。多个市场可能同时受一场冲击影响。上面不计本机临时重跑的结果。</p>
    <div class="between wrap"><a class="lnk" href="#audit?trial=language">核对缺报时段 ${ic("next",13)}</a><a class="lnk" href="#live?archived=bands&phase=miss">384 条都没抓住 ${ic("next",13)}</a><a class="lnk" href="#live?archived=bands">看已校准的预报 ${ic("next",13)}</a></div>`;
  }
  Q.coverage=async (t,i,mode)=>{
    const pop=popup(title,`<div id="ev-content">${Q.loader("从原始签发与结算记录读取整点样本")}</div>`,{class:"large"});
    const el=$("#ev-content");
    const data=await(ready??=read());
    if(!pop.open||!el.isConnected)return;
    const sample=data[mode+"word"];
    let row=sample.findIndex(r=>r.t===t&&r.a===i);
    if(row<0)row=Math.max(0,sample.findIndex(r=>r.kind==="earlier"));
    view={data,key:"word",mode,row};
    paint();
  };
  action("ev-pick",v=>{
    const s=view;
    s.row=+v;
    for(const b of Q.$$(".ev-cell"))b.setAttribute("aria-pressed",String(+b.dataset.id===s.row));
    $("#ev-steps").innerHTML=inspectTable(s);
    if(innerWidth<720)$("#ev-steps").scrollIntoView({block:"start"});
  });
  action("ev-mode",id=>{view.mode=id;paint()});
  action("ev-key",id=>{view.key=id;paint()});
  action("ev-export",()=>{
    const s=view;
    S.csv("QuantLLM-"+s.key+"-"+s.mode+"-bands.csv",[
      ["market","origin_utc","time_utc","q05_bp","median_bp","q95_bp","actual_bp","outside"],
      ...s.rows.flatMap(r=>r.line.map(x=>[r.asset,r.t,x.t,x.lo,x.mid,x.hi,x.y,x.out]))]);
  });
})();
