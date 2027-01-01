/* One message, different workloads. Every line is a mixture of paired losses,
   never a change to a signed market prediction. */
(() => {
  "use strict";
  const {$,esc,doc,pc,num,sign,tone,help,tip,chip,range,clamp,action,popup,ic,link}=Q;
  const {kpi,opts,top,pct,interval,route,changed,vals,sections}=Q.value;
  const wordLabels={W:"行为词 W",V:"新词 V",H:"历史水平 H",C:"改价与速度 C",S:"形态 S",direct:"直接存原题概率",calibrated:"概率档再校准",D:"监督树 D"};
  const questions={RV:"波动放大到 1.3 倍以上",N:"成交速度超过 1.75 倍"};
  const positive="#087768",negative="#af4d26",color=x=>x>0?positive:negative;
  const axis="#718098",pale="#e4e9f2",ink="#2a364f",blue="#334eca";
  const line=(x,y,a,b,c=pale,width=1,dash="")=>`<path d="M${x} ${y}L${a} ${b}" stroke="${c}" stroke-width="${width}" fill="none" stroke-dasharray="${dash}"/>`;
  const dot=(x,y,c,r=4)=>`<circle cx="${x}" cy="${y}" fill="${c}" r="${r}" stroke="white" stroke-width="2"/>`;
  const text=(x,y,label,c=axis,anchor="middle",weight=450,size=12)=>`<text x="${x}" y="${y}" fill="${c}" text-anchor="${anchor}" font-size="${size}" font-weight="${weight}">${esc(label)}</text>`;
  const scale=100000;
  const weighted=(v,f)=>v[0]*(1-f)+v[1]*f;
  const changeAt=(a,b)=>{
    const left=b[0]-a[0],right=b[1]-a[1];
    if(left>=0&&right>=0)return [null,"W 在整段都较低"];
    if(left<=0&&right<=0)return [null,"对照在整段都较低"];
    const r=-left/(right-left);
    return [r,(left<right?"高于 ":"低于 ")+pc(r,1)+" 时，W 的历史误差更低"];
  };
  const badge=v=>`<b class="${tone(v)}">${sign(v,2)}</b>`;
  function summary(s,g){
    const c=s.data.checks.find(row=>row.group===g&&row.task===s.task&&row.ref===s.ref&&100*Number(row.r)===s.rate);
    if(!c)return "拖到 0、25、50、75 或 100% 查看配对区间。";
    return "95% 区间 "+interval(+c.low*scale,+c.high*scale,2)+"　·　"+c.wins+" / "+c.markets+" 个市场改善";
  }
  function costChart(s){
    const a=s.values.W,b=s.values[s.ref],diff=a.map((d,j)=>scale*(b[j]-d));
    const [cross]=changeAt(a,b);
    const high=Math.max(...diff,0),low=Math.min(...diff,0);
    const margin=Math.max(1,(high-low)*.18);
    const x=r=>56+465*r, y=z=>23+164*(high+margin-z)/(high-low+2*margin);
    const fraction=s.rate/100,chosen=weighted(diff,fraction);
    function shade(start,stop){
      const a=weighted(diff,start),b=weighted(diff,stop),c=color((a+b)/2);
      return `<path fill="${c}" opacity=".10" d="M${x(start)} ${y(0)}L${x(start)} ${y(a)}L${x(stop)} ${y(b)}L${x(stop)} ${y(0)}Z"/>
       ${line(x(start),y(a),x(stop),y(b),c,2.2)}`;
    }
    const split=cross==null?shade(0,1):shade(0,cross)+shade(cross,1);
    return `<svg class="v-graph" viewBox="0 0 552 223" role="img" aria-label="根据改问新题比例计算行为词的分数优势">
       ${[0,.25,.5,.75,1].map(v=>line(x(v),22,x(v),187)+text(x(v),211,pc(v,0))).join("")}
       ${[high,low].filter(v=>Math.abs(y(v)-y(0))>18).map(v=>line(x(0),y(v),x(1),y(v),pale,1,"4 3")+text(47,y(v)+4,num(v,1),axis,"end")).join("")}
       ${line(x(0),y(0),x(1),y(0),"#95a6bb",1.3)}${text(47,y(0)+4,"0",axis,"end")}
       ${split}
       ${cross==null?"":line(x(cross),y(0),x(cross),188,axis,1,"4 3")+dot(x(cross),y(0),ink,4.6)+text(x(cross),y(0)-11,pc(cross),ink,"middle",600,13)}
       ${line(x(fraction),21,x(fraction),188,blue,1.2,"4 2")}
       ${dot(x(fraction),y(chosen),blue,6.3)}
       ${text(x(fraction),13,pc(fraction,0),blue,"middle",640,14)}
    </svg>`
  }
  function costDetail(s){
    const {rate,ref,values}=s;
    const f=experiments/rate/100,old=weighted(values[ref],f),cost=weighted(values.W,f);
    const d=(old-cost)*scale;
    const [cross,msg]=changeAt(values.W,values[ref]);
    const rows=Object.entries(values).map(([k,vals])=>[k,vals,weighted(vals,f)]).sort((a,b)=>a[2]-b[2]);
    return `<section class="card"><div class="cardtop"><h2>改问新题的比例</h2><span class="v-key">${rate}%</span></div>
        <div class="v-inner">
         <div class="v-split">
          <div><b>${100-rate} 次</b>原题</div>
          <span><i style="width:${rate}%"></i></span><div>六道新题中任选 <b>${rate} 次</b></div>
         </div><div id="v-slide"></div>
         <div class="v-chartcap"><h3>W 少错多少</h3><span>对照减 W，Brier × 10⁵</span></div>
         ${costChart(s)}
         <div class="v-choice">${badge(d)} <span>${d>0?"行为词误差较低":d===0?"两项相同":"对照误差较低"}　·　${summary(s,s.g)}</span></div>
        </div></section>
       <section class="card"><div class="cardtop"><h2>同样的五位，留下什么？</h2>${doc("experiments/meaning/latequery/reuse/paired.csv","配对区间")}</div>
        <div class="v-inner">
         <div class="v-flip"><b>${msg}</b><span>${cross===null?"两端点排序相同。":"交点由当前历史样本点估计求得。"}对照为${wordLabels[ref]}。</span></div>
         <div class="scroll"><table class="v-prices"><thead><tr><th>存下的内容</th><th>原题</th><th>新题均值</th><th>当前</th></tr></thead><tbody>
          ${rows.map(([k,v,total])=>`<tr class="${k==="W"?"v-first":k===s.ref?"v-second":""}"><td>${k==="W"?wordLabels[k]:`<button class="lnk" data-act="v-rework" data-id="${k}">${wordLabels[k]}</button>`}</td>
           <td>${num(v[0],6)}</td><td>${num(v[1],6)}</td><td><b>${num(total,6)}</b></td></tr>`).join("")}
         </tbody></table></div>
         <p>表内为单次查询的平均 Brier，越低越好。点任一对照重画曲线。若事先只有一个问题，可以把五位全用来记录这道题的概率。换题后，所有编号都能配上同样大小的接收表。</p>
        </div>
        </section>`;
  }
  let current;
  action("v-rework",k=>changed(current,{vs:k,rate:current.rate}));
  sections.reuse=s=>{
    current=s;
    s.task=s.opt.question==="N"?"N":"RV";
    s.values=s.data.lines[s.g][s.task];
    s.ref=Object.hasOwn(s.values,s.opt.vs)&&s.opt.vs!=="W"?s.opt.vs:"calibrated";
    s.rate=vals(s.opt.rate,75,0,100);
    const buttons=doc("experiments/meaning/latequery/reuse/README.md","计算方法");
    const refs=Object.fromEntries(Object.keys(s.values).filter(k=>k!=="W").map(k=>[k,wordLabels[k]]));
    s.host.innerHTML=`<div class="sig v">
      ${top(s,"只留五位，存词还是存一个概率？","假设日后查 100 次档案，有几次会改问原本没想到的问题？每次只问一道题。",buttons)}
      <section class="card v-picker between wrap">
       <label>最初只关心 <select id="v-q">${opts(questions,s.task)}</select></label>
       <label>行为词 W　对比 <select id="v-b">${opts(refs,s.ref)}</select></label></section>
      <div class="v-grid" id="v-change"></div>
      <div class="v-tail"><span>新问题涉及前后半小时的波动、成交集中与大幅折返，六题等概率抽取。两种方案都用同一批早期记录学习答案。</span>
       <a class="lnk" href="#signal?view=extra">看追加六题的现场预报 ${ic("arrow",15)}</a></div></div>`;
    const slider=document.createElement("input");
    slider.type="range";slider.min=0;slider.max=100;slider.value=s.rate;slider.setAttribute("aria-label","改问其他问题的比例");
    const update=()=>{
      const focus=document.activeElement===slider;
      // Preserve the slider during pointer drags. Only repaint the changing parts.
      const box=$("#v-change");
      const tmp=document.createElement("div");tmp.innerHTML=costDetail(s);
      if(!box.childElementCount){box.innerHTML=tmp.innerHTML;$("#v-slide").append(slider)}
      else{
        for(const k of [".v-key",".v-split",".v-graph",".v-choice",".v-flip",".v-prices"]){
          $(k,box).replaceWith($(k,tmp));
        }
      }
      if(focus&&document.activeElement!==slider)slider.focus({preventScroll:true});
    };
    update();
    slider.oninput=()=>{s.rate=+slider.value;update()};
    slider.onchange=()=>{try{history.replaceState(null,"",route(s,{rate:s.rate}))}catch{}};
    $("#v-q").onchange=e=>changed(s,{question:e.target.value,rate:s.rate});
    $("#v-b").onchange=e=>changed(s,{vs:e.target.value,rate:s.rate});
  };

  const names=["相对波动","成交笔数","净位移","主动净买","单跳集中度"];
  function terms(s){
    const {entry:r,h,gap}=s;
    const a=r.resolution*scale,b=r.calibration*scale;
    const delta=(a+b);
    return `<section class="card v-term"><div class="cardtop"><h2>等 ${gap} 分钟，观察 ${h} 分钟</h2><span class="v-delta ${tone(r.percent)}">${pct(r.percent,2)}</span></div>
      <div class="v-inner">
       <div class="v-facts">
         ${kpi("W 的 Brier",num(r.model,6),"五类等权")}
         ${kpi("C 的 Brier",num(r.reference,6),"五类等权")}
         ${kpi("改善的市场",r.wins+" / "+r.assets,num(r.n)+" 条")}
       </div>
       <div class="v-chartcap"><h3>分开看每类问题</h3><span>降损 %</span></div>
       <div class="v-breakdown">
        ${names.map((n,j)=>{
          const y=100*(1-r.family.W[j]/r.family.C[j]);
          return `<div><span>${n}</span><div><i class="${tone(y)}" style="width:${Math.min(50,5*Math.abs(y))}%;${y>=0?"left:50%":"right:50%"}"></i></div>${badge(y)}</div>`
        }).join("")}
       </div>
       <div class="v-chartcap"><h3>编号分不清，还是概率报偏了？</h3>${help("按测试月和编号分组。区分度看各组实际发生率离月均有多远，偏差看原查表概率与对应组实际发生率之间的均方差。两项基于测试期分组实际频率计算，低频词受有限样本波动影响。")}</div>
       <div class="v-counted"><div><small>分组区分度</small>${badge(a)}</div> + <div><small>查表偏差</small>${badge(b)}</div> = <div><small>合计</small>${badge(delta)}</div></div>
       <p>分解项恒等相加为 C 减 W 的绝对分差（×10⁵），清晰定位区分度与校准偏差各自贡献。${a>0&&b<0?"W 分组后的发生率相差更大，查表概率偏离幅度也相应更大。":""}</p>
      </div></section>`;
  }
  function timeline(s){
    const {windows:u}=s.block,h=s.h,gap=s.gap;
    const button=(g,k)=>{
      const v=u[g+"+"+k],d=v.percent;
      const style=`background:rgba(${d>=0?"7,135,109":"193,71,28"},${.04+Math.min(.19,.065*Math.abs(d))})`;
      return `<a href="${route(s,{h:k,wait:g})}" class="${tone(d)}" style="${style}" ${h===k&&gap===g?'aria-current="true"':""} aria-label="等${g}分钟，观察${k}分钟，${pct(d)}" ${tip("95% 区间 "+interval(...v.ci,2))}>${pct(d,2)}</a>`
    };
    return `<section class="card"><div class="cardtop"><h2>哪一段未来？</h2><span class="meta">点下方数值，移动起点或终点</span></div>
      <div class="v-inner">
        <div class="v-trace"><div class="v-schedule">
         <div><span>已知</span><i>过去一小时</i></div>
         <div><span>待验证</span><b style="left:${gap/65*100}%;width:${h/65*100}%;"></b><i style="left:${gap/65*100}%;width:${h/65*100}%;">${h>=15?h+" 分钟":""}</i></div>
        </div><div class="between"><span>−60</span><span>0　起报</span><span>+65 分钟</span></div></div>
        <div class="v-chartcap"><h3>固定开头，把时间拉长</h3><span>W 相对 C　·　降损 %</span></div>
        <div class="v-blocks"><div>何时开始</div>${[5,15,30,60].map(v=>`<div>看 ${v} 分钟</div>`).join("")}
          ${[0,5].map(g=>`<div>${g===0?"立即":"等 5 分钟"}</div>${[5,15,30,60].map(v=>button(g,v)).join("")}`).join("")}
        </div>
        <div class="v-chartcap"><h3>只看五分钟，开始得越来越晚</h3></div>
        <div class="v-blocks">${[0,5,15,30,60].map(v=>`<div>等 ${v} 分钟</div>`).join("")}${[0,5,15,30,60].map(g=>button(g,5)).join("")}</div>
        <p>等待期间不更新输入。手工码 C 数改价次数与成交加速。所有读者都沿用原来的词，只用开发样本给不同时间窗重做查表。</p>
      </div></section>`;
  }
  sections.timing=s=>{
    s.block=s.data.timing.groups[s.g];
    s.gap=+s.opt.wait;s.h=+s.opt.h;
    if(!s.block.windows[s.gap+"+"+s.h]){s.gap=5;s.h=60}
    s.entry=s.block.windows[s.gap+"+"+s.h];
    s.host.innerHTML=`<div class="sig v">
      ${top(s,"为什么五分钟输，一小时赢？","先不改变起报时间，只移动评分窗口。青色表示行为词更准，棕色表示手工码更准。",doc("experiments/meaning/timing/README.md","完整分解"))}
      <div class="v-grid">${timeline(s)}${terms(s)}</div>
      <div class="v-tail"><span>所选窗口的降损 ${pct(s.entry.percent,3)}，七天块 95% 区间 ${interval(...s.entry.ci,3)}。零缓冲窗口用于与 5 分钟缓冲窗口进行对照分解。</span>
        <a class="lnk" href="#signal?view=lab&g=${s.g}">查看 66 个原题 ${ic("arrow",16)}</a></div>
     </div>`;
  };
})();
