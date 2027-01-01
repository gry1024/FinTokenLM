/* One ten-byte broadcast, two readers. Derive both forecasts again from
   the actual bytes and two private bins, rather than displaying a mock code. */
(()=>{
  "use strict";
  const {S,D,W,ic,esc,pad,stamp,hm,md,num,sign,pc,bp,pp,sum,mean,range,link,word,
      glyph,chip,segment,action,doc,tip,help,notify,popup,$,$$}=Q;
  const name="project_parity_logistic";
  const start=1798723500;
  const key=k=>k===0?"波动":"成交", prompt=k=>k===0?"越线":"加速";
  const bits=(v,n)=>v.toString(2).padStart(n,"0");
  const arms={none:"只看本地档",w_logistic:"原行为词 W",project_local23_logistic:"独立分配 2+3",
       project_local55_logistic:"各发 5 位",project_continuous:"连续双概率"};
  const nsig=(v,d=2)=>sign(v,d)+"%";
  const groupNames={client:"原 16 个市场",cohort:"另 32 个市场",early:"早一年 16 个市场"};
  const local=(v,k)=>k===0?v>>2:((v&3)<<1)+((v>>2)&1);
  const rowAt=(s,id,q=s.t)=>s.pack.frames[q].prob[id];
  const arrow=()=>ic("arrow",15);
  let M;
  function decode(hex){
    const line=hex.match(/../g).map(x=>bits(parseInt(x,16),8)).join("");
    return range(16).map(j=>parseInt(line.slice(j*5,j*5+5),2));
  }
  function select(s){
    s.row=s.pack.frames[s.t];
    s.codes=decode(s.row.packet);
    s.v=s.codes[s.i];
    s.a=s.pack.assets[s.i];
    s.bins=s.row.side[s.i];
    s.x=s.pack.answer[s.t];
    s.edit=s.v;
    s.revealed=false;
  }
  function heading(s){
    const pages=[["live","A 组 · GLM"],["pair","B 组 · NEO"]];
    return `<div class="page-head">
      <div><h1>一条消息，两位读者</h1><p>风控视角关注波动越线，连续视角关注成交加速。仅广播 5 位共享行为码，检验双视角各自获得的信息增益。</p></div>
      <div class="row wrap">
        <button class="btn" data-act="bit-intro">${ic("info",15)}消息怎么学</button>
        <button class="btn dark" data-act="bits-dl">${ic("download",15)}取出 10 字节</button>
      </div></div>
      <div class="between wrap desk-options">
         ${segment(pages,s.group,"msg-group")}
         <div class="row"><span class="meta">起报时间</span><div class="time-stepper">
          <button data-act="msg-step" class="btn icon small" data-id="-1" aria-label="上一轮" ${s.t===s.times[0]?"disabled":""}>${ic("prev",15)}</button>
          <button data-act="msg-clock" class="time-caption">${md(s.t)} ${ic("down",15)}</button>
          <button data-act="msg-step" class="btn icon small" data-id="1" aria-label="下一轮" ${s.t===s.times.at(-1)?"disabled":""}>${ic("next",15)}</button></div>
         </div>
      </div>`;
  }
  function tape(s){
    return `<section class="card wire-card">
       <div class="cardtop"><h2>发送端 <span class="meta">16 个市场　·　每个 5 位　·　共 80 位</span></h2>
         <div class="row"><span class="meta desktop">签发 ${stamp(s.row.ms/1000).slice(11)}</span>
            <button data-act="bit-packet" class="wire-hex" ${tip("查看原始位流和预测摘要")}>${s.row.packet.match(/../g).join(" ")} ${ic("external",13)}</button></div></div>
       <div class="msg-tape" role="group" aria-label="选择市场查看消息">
       ${s.codes.map((v,j)=>`<button class="mini-code" data-act="msg-pair" data-id="${j}" aria-pressed="${j===s.i}">
          <b>${s.pack.assets[j]}</b><span class="mini-bits">${bits(v,5).split("").map((x,k)=>`<i class="bit${x}"></i>`).join("")}</span>
          <small>${bits(v,5)}</small></button>`).join("")}
       </div>
       <div class="cardfoot"><span>从左到右按固定市场顺序发送。点一个市场，拿它的 5 位在下方拆开看。</span>
        <span>目标时段　${hm(s.t+300)} – ${hm(s.t+3900)}</span></div>
      </section>`;
  }
  function probability(s,v=s.edit){
    return [0,1].map(k=>s.table.table__project_parity_logistic[k][s.bins[k]][local(v,k)]);
  }
  function lane(s,k){
    const v=s.edit,j=local(v,k),a=s.a;
    const before=s.table.table__none[k][s.bins[k]][0],after=probability(s)[k];
    const raw=s.row.prob.project_continuous[s.i][k];
    const method=k?"数据视角":"风控视角";
    const state=(k?"N":"R")+pad(s.bins[k]);
    const question=k?"平滑笔数比会超过 1.75 倍吗？":"实现波动会超过 "+bp(s.pack.gates[s.i],2)+" 吗？";
    const decoded=k?"取后两位，补上共用位":"读取前三位";
    const arm=bits(v,5);
    const row=s.table.table__project_parity_logistic[k][s.bins[k]].slice(0,8);
    const colors=k?["speed","speed","common"]:["risk","risk","common"];
    const actual=s.revealed&&s.x;
    const yes=actual&&(k?(actual.ratio[s.i]>1.75):(actual.rv[s.i]>s.pack.gates[s.i]));
    const swapped=v!==s.v;
    return `<section class="card lane ${k?"speed-lane":"risk-lane"}">
        <div class="between wrap"><h3>${method}</h3><span class="reader-badge">${k?"成交档":"波动档"}　${state}</span></div>
        <div class="readout-index"><span>${decoded}</span>
          <div class="little-bits">${bits(j,3).split("").map((c,n)=>`<b class="${colors[n]}">${c}</b>`).join("")}</div>
          ${arrow()} <b>第 ${j} 档</b></div>
        <p>${question}</p>
        <div class="desk-prob"><div><span>只看本地档</span><b>${pc(before,2)}</b></div>
         ${ic("arrow",22)}<div class="p-change"><span>${swapped?"试换消息":"收到消息"}</span><b>${pc(after,2)}</b></div></div>
        <div class="prob-scale"><div style="width:${after*100}%"></div><i style="left:${before*100}%"></i></div>
        <div class="between wrap side-comp"><span>变化 ${pp(after-before,2)}</span><span>连续传送 ${pc(raw,2)}</span></div>
        <button class="bin-guide" data-act="msg-table" data-id="${k}" aria-label="展开本地读表">
          ${state} 读表 ${ic("external",12)}<span class="lookup-bar">${row.map((p,i)=>`<i style="opacity:${.12+.88*p/Math.max(...row)}" class="${i===j?"matched":""}"></i>`).join("")}</span></button>
        ${actual?`<div class="msg-answer"><div class="between wrap"><b>${k?"笔数比 "+num(actual.ratio[s.i],3)+" 倍":"实际波动 "+bp(actual.rv[s.i],2)}</b>
           ${chip((yes?"已":"未")+prompt(k),yes?"warn":"good")}</div>
          <div class="meta">本轮平方误差　${num((before-yes)**2,5)} ${arrow()} ${num((after-yes)**2,5)}</div></div>`:""}
       </section>`;
  }
  function readers(s){
    const v=s.edit,swapped=v!==s.v;
    const original=probability(s,s.v);
    const diff=Math.max(...original.map((x,k)=>Math.abs(x-s.row.prob[name][s.i][k])));
    const w=s.row.code.w[s.i],code=bits(v,5);
    return `<div class="tworead">
       <section class="card pivot">
         <div class="between wrap"><h2>${s.a} <span class="meta">/ USDT</span></h2>${chip(swapped?"试换消息":"签发原件",swapped?"warn":"good")}</div>
         <div class="big-bits" role="group" aria-label="改变编号">${code.split("").map((x,k)=>`<button class="${k===2?"common":k<2?"risk":"speed"}" data-act="msg-flip" data-id="${k}" aria-label="翻转第 ${k+1} 位，当前为 ${x}">${x}</button>`).join("")}</div>
         <div class="bit-brace"><span>波动</span><span>共用</span><span>成交</span></div>
         <div class="between wrap"><b>消息编号　${v}</b>${swapped?`<button data-act="msg-flip" class="lnk">${ic("refresh",13)}恢复 ${s.v}</button>`:`<span class="meta">5 位</span>`}</div>
         <p>${swapped?"当前为单步位翻转敏感性试算，恢复原消息后可对照实况核验。":"点一下中间一位，两边会一起变。左右各两位只影响自己的读者。"}</p>
         <hr>
         <div class="between"><b>原行为词</b><a href="${link("words",{id:w})}">${word(w,23)}</a></div>
         <p>同一编码器有 66 项输出。这里取其中 9 项为两人另编一个号，原行为词 W 保留作对照。</p>
       </section>
       ${lane(s,0)}${lane(s,1)}
     </div>
     <div class="between wrap msg-actions">
       <span class="meta">${swapped?"敏感性试算模式，不影响原始存档。":"从原始 10 字节重算，和预报的最大差 "+diff.toExponential(1)+"。"} ${help("只把该市场的 5 位和读者自己的当前档交给查表函数。对照存档概率在网页数据中保留六位小数。")}</span>
       <div class="row wrap">
         <button class="btn" data-act="msg-queue">${ic("table",15)}各看三只</button>
         <button class="btn primary" data-act="msg-show" ${!s.x||swapped?"disabled":""}>${ic(s.revealed?"hide":"eye",15)}${!s.x?"尚未结算":s.revealed?"收起结果":"揭晓两个结果"}</button>
       </div>
     </div>`;
  }
  function queue(s,k,arm){
    const p=s.row.prob[arm].map(r=>r[k]);
    const order=range(p.length).sort((a,b)=>p[b]-p[a]||a-b);
    const thr=p[order[2]];
    const selected=order.filter(i=>p[i]>thr);
    const tied=order.filter(i=>p[i]===thr);
    const w=(3-selected.length)/tied.length;
    const obs=s.x;
    return [...selected,...tied].map(i=>({
       a:s.pack.assets[i],weight:p[i]>thr?1:w,p:p[i],
       result:obs?(k?obs.ratio[i]>1.75:obs.rv[i]>s.pack.gates[i]):null
    }));
  }
  function queueBody(s,k){
    return `<h3>${k?"成交加速":"波动越界"}</h3>
        <div class="review-groups">${[["none","只看本地"],[name,"五位消息"],["w_logistic","原词 W"],["project_continuous","连续双概率"]].map(([arm,label])=>{
          const pick=queue(s,k,arm),count=s.x?sum(pick.map(r=>r.weight*Number(r.result))):null;
          return `<div><span>${label}</span><div class="row wrap">${pick.map(r=>`<span class="chip ${s.revealed&&r.result?"good":""}" ${tip("预测 "+pc(r.p,2)+(s.revealed?(r.result?" · 命中":" · 未命中"):""))}>${r.a}${r.weight<1?" ×"+num(r.weight,2):""}</span>`).join("")}</div>
              <strong>${s.revealed?num(count,2)+" 次":"—"}</strong></div>`;
        }).join("")}</div>`;
  }
  function savedBits(s){
    const panel=s.rate.panels[s.sample],all=panel.models,q=all["P"+s.width],original=all.W,raw=all.C;
    const max=Math.max(...range(8).map(j=>all["P"+(j+1)].mean),raw.mean,q.mean);
    const yes=s.rate.comparisons.find(c=>c.group===s.sample&&c.method==="P5"&&c.baseline==="C");
    const sm=Object.fromEntries(s.rate.smooth.filter(c=>c.group===s.sample).map(r=>[r.name,r]));
    const checks=s.rate.reviews.filter(r=>r.group===s.sample&&r.comparison==="none");
    const show=k=>{
      const r=checks.find(g=>g.axis===k);
      return r?sign(r.extra_per_100h,2)+" ["+num(r.lower,2)+", "+num(r.upper,2)+"]":"—";
    };
    return `<section class="card rate-card">
      <div class="cardtop"><h2>再发一位，值得吗？</h2>${segment(Object.entries(groupNames),s.sample,"rate-sample")}</div>
      <div class="rate-grid"><div>
       <div class="between wrap"><h3>两项降损的均值 ${help("各自相对本地档的 Brier 降幅，先按交易对小时合计，再对两项任务等权平均。越高越好。")}</h3><span class="meta">${num(panel.rows)} 个市场小时　·　${panel.months.join(" 至 ")}</span></div>
       <div class="rate-tower" role="group" aria-label="选择公共消息宽度">
          <div class="ceiling" style="bottom:${raw.mean/max*78}%"><span>连续 ${num(raw.mean,2)}%</span></div>
          ${range(8).map(i=>{
            const x=all["P"+(i+1)];
            return `<button class="tower" data-act="rate-pick" data-id="${i+1}" aria-pressed="${i+1===s.width}" aria-label="${i+1} 位，平均降损 ${num(x.mean,2)}%">
             <span>${num(x.mean,2)}</span><i style="height:${x.mean/max*78}%"></i><b>${i+1} 位</b>
            </button>`;
          }).join("")}
       </div>
       <div class="rate-lab">
         ${[["同奇偶 "+s.width+" 位",q],["原 5 位 W",original],["连续 64 位",raw]].map(([label,m])=>`<div><span>${label}</span><b>${num(m.mean,3)}%</b><small>档案 ${num(m.shared_per_row,2)} B / 次</small></div>`).join("")}
       </div>
       <p class="meta">字节开销按消息体、映射与读表实际长度分摊核算。</p>
      </div>
      <div class="rate-story">
        <div class="between wrap"><h3>选中 ${s.width} 位</h3><span class="meta">16 个市场每轮 ${s.width*2} B</span></div>
        <div class="rate-digits"><div>波动降损<strong>${nsig(q.risk)}</strong></div><div>成交降损<strong>${nsig(q.speed)}</strong></div></div>
        <p>比连续双概率的平均降损${q.vs_C[0]>0?"高":"低"} ${num(Math.abs(q.vs_C[0]),3)} 个百分点。七日块 95% 区间 [${num(q.vs_C[1],3)}, ${num(q.vs_C[2],3)}]。</p>
        <hr><h3>固定 5 位，每人每小时查三只</h3>
        <p>相对只看本地档，每 100 小时多查到的次数及区间</p>
        <div class="mini-compare"><div>越线 <b>${show("risk")}</b></div><div>加速 <b>${show("speed")}</b></div></div>
        ${yes?`<p>预设保留标准${yes.pass?"在本组达标":"在本组待进一步检验"}。读表经相邻档平滑后，5 位平均降损 ${num(sm.P5?.mean,2)}%，连续 ${num(sm.C?.mean,2)}%。</p>`:
           `<p>开发组用于探索位宽与性能的权衡，跨市场稳健性以两组留出样本综合评估。</p>`}
      </div></div>
      <div class="cardfoot"><span>各位宽独立拟合，可同时对比共享短码的有效性与不同位宽下的信息保留率。</span>
          ${doc("experiments/rate/位宽实证.md","看完整位宽、平滑对照与成本")}</div>
    </section>`;
  }
  function replaceRead(s){
    $("#readers").innerHTML=readers(s);
  }
  function paint(s){
    s.host.innerHTML=heading(s)+`<div id="wire">${tape(s)}</div><div id="readers">${readers(s)}</div>
       <div id="rate-panel">${savedBits(s)}</div><div class="cardfoot packet-footer">
        <span>消息编号 P5、序列中的 W 和同样 5 位的替代码各有各的读法。</span>
        <div class="row wrap">${doc("docs/两位读者前瞻.md","原始约定")}<a class="lnk" href="#audit?trial=desk">全部前瞻 ${ic("next",13)}</a></div>
      </div>`;
  }
  function go(group,t,a){location.hash=link("desk",{g:group,t,a});}
  action("msg-group",id=>go(id,start));
  action("msg-pair",v=>{const s=M;s.i=+v;select(s);
    history.replaceState(null,"",link("desk",{g:s.group,t:s.t,a:s.a}));
    $$(".mini-code").forEach((e,j)=>e.setAttribute("aria-pressed",j===s.i));replaceRead(s);});
  action("msg-step",d=>go(M.group,M.times[M.times.indexOf(M.t)+(+d)],M.a));
  action("msg-clock",()=>{
    const s=M;
    Q.pick("选择一份实际报文",s.times.slice().reverse().map(t=>({text:stamp(t),html:ic("clock",15)+stamp(t).slice(0,16)+"<span>"+(s.pack.answer[t]?"已结算":"待结算")+"</span>",select:()=>go(s.group,t,s.a)})),"按日期或时间查找");
  });
  action("msg-flip",k=>{
    const s=M;s.edit=k==null?s.v:s.edit^(1<<(4-(+k)));s.revealed=false;replaceRead(s);
  });
  action("msg-show",()=>{M.revealed=!M.revealed;replaceRead(M);});
  action("msg-queue",()=>{
    const s=M;
    popup("同一份预报，各查三只",`<div class="prose">
      <p>${md(s.t)}　·　${s.group==="live"?"A":"B"} 组原始报文。两边按自己的目标各自排序，平分时按入选概率分配。${s.revealed?"绿色为命中。":"在主页面揭晓结果后可看命中情况。"}</p>
      ${queueBody(s,0)}${queueBody(s,1)}
      <p class="meta">网页按存档中保留六位小数的概率比较，整组报告用原始浮点数。</p>
      <div class="row wrap between"><a class="lnk" href="#audit?trial=desk">看整组结果 ${ic("next",14)}</a><a class="lnk" href="experiments/steering/classroom/index.html" target="_blank">把同一份报文传给另一市场 ${ic("external",14)}</a></div>
    </div>`,{class:"large"});
  });
  action("msg-table",id=>{
    const s=M,k=+id;
    const r=s.bins[k],v=local(s.edit,k),table=s.table.table__project_parity_logistic[k];
    popup(key(k)+"读者的 32 × 8 查表",`<div class="prose"><p>只用当前${key(k)}档和从消息读到的三位。高亮项为第 ${r} 行、第 ${v} 列，从 0 开始计。</p></div>
     <div class="scroll"><table class="code-grid"><thead><tr><th>本地档</th>${range(8).map(j=>`<th>${bits(j,3)}</th>`).join("")}</tr></thead>
     <tbody>${table.map((row,i)=>`<tr class="${r===i?"active":""}"><td>${(k?"N":"R")+pad(i)}</td>
          ${row.slice(0,8).map((p,j)=>`<td class="${r===i&&v===j?"spot":""}">${pc(p,2)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`,{class:"large"});
    $(".code-grid .spot").scrollIntoView({block:"center",inline:"nearest"});
  });
  action("bit-intro",()=>{
    popup("从条件预测到 5 位消息",`<div class="prose">
     <p>每个市场给发送端一小时成交记录。编码器估计 66 项后续事件概率。原行为词 W 按整组预测聚类。这里另做一次针对两位读者的压缩，取八个相对波动门槛换算成绝对越线概率，再取一个成交加速概率。</p>
     <p>发送端知道过去一小时的波动档 R 和成交笔数档 N。它给两个概率各拟合八个中心。原本有 64 种组合，约束两个档号同为奇数或同为偶数，只剩 32 种。选择与原预测最接近的一对，发 5 位便够。</p>
     <p>成交加速采用小时笔数相对历史单位的比值，分子分母各加 0.2。风控视角读取前三位，数据视角组合后两位与共用位。每人用自己的本地档和这三位查一张表，得到校准过的预测。读表只用 10 月至 11 月已经结算的记录。</p>
     <p>每个市场发一条。十字节是一组 16 个市场的有效载荷，假定时钟、市场顺序和查表已经同步。网络协议、行情获取、读表和计算都有额外成本。</p>
     ${doc("experiments/dispatch/README.md","算法与读表")}　${doc("experiments/rate/位宽实证.md","先看结果")}
    </div>`);
  });
  action("bit-packet",()=>{
    const s=M;
    popup("原始报文",`<div class="prose"><p>${stamp(s.t)}　·　10 字节，按高位在前读取。从左往右每 5 位代表一个市场，允许跨字节。当前选择第 ${s.i+1} 个市场。</p>
      <div class="bit-hex">${s.codes.map((x,k)=>`<div class="${k===s.i?"one":""}"><span>${s.pack.assets[k]}</span><code>${bits(x,5)}</code></div>`).join("")}</div>
      <p>报文的十六进制表示</p><pre>${s.row.packet.match(/../g).join(" ")}</pre>
      <p>本轮完整预测文件的 SHA-256</p><pre>${s.row.hash}</pre>
      <a class="lnk" href="${s.group}/desk/calls/${s.t}.json" target="_blank">原始回执 ${ic("external",13)}</a>
    </div>`);
  });
  action("bits-dl",()=>QPacket.download(Uint8Array.from(M.row.packet.match(/../g),v=>parseInt(v,16)),M.group+"-"+M.t+".bin"));
  action("rate-pick",width=>{M.width=+width;$("#rate-panel").innerHTML=savedBits(M);});
  action("rate-sample",sample=>{M.sample=sample;$("#rate-panel").innerHTML=savedBits(M);});
  Q.views.desk=async(opt,host,valid)=>{
    const [db,rate]=await Promise.all([S.file("desk"),S.file("rate")]);
    if(!valid())return;
    const group=opt.g==="pair"?"pair":"live",pack=db[group],times=Object.keys(pack.frames).map(Number).sort((a,b)=>a-b);
    const a=pack.assets.includes(opt.a)?opt.a:group==="pair"?"NEO":"GLM",i=pack.assets.indexOf(a);
    const t=pack.frames[opt.t]?+opt.t:pack.frames[start]?start:times[0];
    const s=M={host,pack,times,table:db.table,t,i,group,rate,sample:"cohort",width:5};
    select(s);paint(s);
  };
})();
