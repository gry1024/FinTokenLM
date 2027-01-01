/* Which records would still trigger an additional reader after calibration?
 * The original full-precision decisions are the source of truth. */
(()=>{
  "use strict";
  const {S,ic,num,link,pc,stamp,records,action,sign,esc,doc,loader,tip,segment}=Q;
  const cols=["t","asset","event","high","p","q","theta","gx","gm","independent","ratio","base","ask","old","full","final","strict"];
  const color=x=>x>0?"pos":x<0?"neg":"";
  const model={gx:"校后 X",gm:"共用校准 · 全问",independent:"组合单独校准 · 全问",ratio:"按需 · 相对波动档",base:"按需 · 去词重训"};
  let active;
  const controls=(group,part)=>`<div class="between wrap bgt-pickers">
    ${QData.pending?.prior?segment([["transfer","同期再抽 32 个"],["prior","早期十个月"]],group,"cal-group","样本"):'<span class="chip">同期再抽 32 个</span>'}
    <div class="seg-links row"><a href="${link("budget",{view:"cal",group})}" ${part==="cal"?'aria-current="true"':""}>组合单独校准</a><a href="${link("budget",{view:"cal",group,part:"shared"})}" ${part==="shared"?'aria-current="true"':""}>共用校准 · 按需追问</a></div></div>`;
  Q.feedbackTabs=controls;
  function examples(s){
    const d=s.stats.examples;
    const list=[d.cancelled_quiet,d.cancelled_event,d.added_event,d.added_quiet,d.closest_skipped].filter(Boolean);
    return `<section class="card">
      <div class="cardtop between wrap"><h2>正确和错误的改判</h2><span class="meta">按类型举例　·　分母是完整样本</span></div>
      <div class="scroll"><table><thead><tr><th>市场</th><th>起报 · 北京</th><th>原 X</th><th>原始门槛 θ</th><th>校后 X</th><th>全问</th><th>按需</th><th>实测 / 线</th><th>效果</th></tr></thead>
      <tbody>${list.map(x=>{
        const cost=(x.final-x.old)*(x.event*5-1);
        const what=x.ask?(x.final?x.event?"新增命中":"新增误报":x.event?"撤销后漏报":"撤掉误报"):"跳过 T";
        return `<tr><td>${esc(x.symbol)}</td><td>${stamp(x.t).slice(0,16)}</td><td>${pc(x.p,2)}</td><td>${pc(x.theta,2)}</td><td>${pc(x.gx,2)}</td><td>${pc(x.gm,2)}</td>
        <td>${pc(x.ask?x.gm:x.gx,2)}</td><td>${num(x.y,3)}</td><td class="${color(cost)}">${what}</td></tr>`;
      }).join("")}</tbody></table></div>
      <div class="cardfoot">读数可能差很多，20% 这条线上却会做同一个决定。跳过的行只用校后 X。全问的概率留作对照。</div></section>`;
  }
  function compare(d){
    return `<section class="card"><div class="cardtop between wrap"><h2>按需加词和谁比</h2><span class="meta">多查一次花 1，命中一次可避免 5 个单位的损失</span></div>
      <div class="scroll"><table><thead><tr><th>对照</th><th>Brier 降幅</th><th>95% 区间</th><th>多查</th><th>多抓</th><th>净省</th><th>95% 区间</th></tr></thead><tbody>
      ${Object.entries(model).map(([k,title])=>{
        const r=d.against[k];
        return `<tr><td>${title}</td><td class="${color(r.brier_gain)}">${sign(r.brier_gain,3)}%</td>
        <td>${r.brier_ci.map(x=>sign(x,3)).join(" ~ ")}%</td>
        <td>${sign(r.extra_checks,0)}</td><td>${sign(r.net_hits,0)}</td><td class="${color(r.saved)}">${sign(r.saved,0)}</td>
        <td>${r.ci_total.map(x=>sign(x,0)).join(" ~ ")}</td></tr>`;
      }).join("")}</tbody></table></div>
      <div class="cardfoot">每个 UTC 日开始时只取已结算记录。前两行和最后两行使用按 X 历史得到的同一条校准曲线。第三行把整套组合单独校准。${doc("experiments/prior/mechanism/共用校准器.md","研究与区间")}</div></section>`;
  }
  Q.feedback=async(s,header)=>{
    const {host,group}=s;
    host.innerHTML=header+loader("核对每日不同的有效提醒门槛");
    const rows=await records.read("shared/"+group,cols);
    if(!s.valid())return;
    active=rows;
    const d=rows.stats,r=d.issued,u=d.against.gx;
    const meter=(tag,val,foot)=>`<div><div class="bgt-tag">${tag}</div><b>${val}</b><p>${foot}</p></div>`;
    host.innerHTML=header+`<div class="stack bgt">
      ${controls(group,"shared")}
      <section class="card"><div class="cardtop between wrap"><h2>只用连续模型的历史校准两边</h2>
        <button class="btn small" data-act="feedback-csv">${ic("download",14)}导出决定差异</button></div>
        <div class="bgt-meters">
        ${meter("实际调用 T",pc(r.normal.fraction,2),num(r.normal.calls)+" / "+num(r.origins)+" 次")}
        ${meter("保留的全问改判",num(r.kept)+" / "+num(r.full_changes),"另有 "+num(r.new_changes)+" 次新改动")}
        ${meter("若要求数学保证",pc(r.strict.fraction,2),"要问 "+num(r.strict.calls)+" 次")}
        ${meter("相对校后 X 净省",sign(u.saved,0),"多抓 "+sign(u.net_hits,0)+"，多查 "+sign(u.extra_checks,0))}
        </div>
        <div class="cardfoot">按天、按交易对反解门槛 θ，只有 θ/2 ≤ X &lt; 4θ/3 时才问 T。当天的原始门槛因历史而异，在 ${pc(d.theta_range[0],2)} 至 ${pc(d.theta_range[1],2)} 之间。</div>
      </section>
      ${examples(rows)}
      ${compare(d)}
      <section class="card bgt-body"><h3>为什么还有一条更贵的调用线</h3>
        <p class="meta">设 X 给出 p，行为读者给出 q。当天的单调校准函数为 g，满足 g(θ)=20%。要让 (3p+q)/4 越过原始门槛 θ，至少需要 q ≥ 4θ−3p。即使 q 取 1 也过不去，才肯定能省掉这次询问。高于 4θ/3 的 p 则肯定无法撤警。</p>
        <p class="meta">历史中用 θ/2 作下界能减少更多调用，也允许漏改。若两套模型各自按自己的历史校准，今天少问一条，明天进入校准器的数据也会改变。${doc("experiments/prior/mechanism/决策.md","看选择性反馈的影响")}</p></section>
    </div>`;
  };
  action("feedback-csv",()=>{
    const r=active,lines=[["market","origin_utc","raw_X_floor","raw_T_floor","theta_floor","g_X_floor","g_mix_floor","asked","strict","cal_X_alarm","all_alarm","partial_alarm","event"]];
    for(let i=0;i<r.n;i++){
      if(r.old[i]===r.full[i]&&r.old[i]===r.final[i])continue;
      lines.push([r.assets[r.asset[i]],stamp(r.t[i],0),...["p","q","theta","gx","gm"].map(k=>r[k][i]/1e4),...["ask","strict","old","full","final","event"].map(k=>r[k][i])]);
    }
    S.csv("shared-"+r.group.split("/")[1]+".csv",lines);
  });
})();
