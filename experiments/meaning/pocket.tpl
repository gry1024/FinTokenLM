<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>读一个行为词 · QuantLLM</title>
<style>
*{box-sizing:border-box}html{background:#f6f8fb;color:#162a43;font:15px/1.6 -apple-system,BlinkMacSystemFont,Inter,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
body{margin:0}h1,h2,p{margin:0}button,select,input{color:inherit;font:inherit}button,select,label.btn,summary{cursor:pointer}button,select,label.btn{border:1px solid #d4dcea;box-shadow:0 1px 1px #16396c08;background:white;font-size:13px;padding:7px 13px;border-radius:7px}button:hover,select:hover,label.btn:hover{background:#edf3ff;border-color:#aac4f3}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #8caeff}
header{background:#fff;border-bottom:1px solid #e0e5ec}nav,main{width:min(1090px,93%);margin:auto}
nav,section,.top,.act,.row,.key,.about,.bit,.line,.switch,.head{display:flex;gap:12px;align-items:center}nav{height:66px;font-size:13px;color:#536680}
nav strong{display:inline-flex;gap:10px;align-items:center;letter-spacing:-.4px;font-size:19px;color:#172b47}nav small{margin-left:auto}nav svg{width:27px}
main{padding:30px 0 50px}.head{margin-bottom:18px;justify-content:space-between}.act{gap:8px}.act button:last-child{background:#214dba;color:white;border-color:#214dba}.act button:last-child:hover{background:#153c9a}
h1{font-size:26px;line-height:1.3;letter-spacing:-.8px}h1 span{font-size:14px;font-weight:400;color:#697995;letter-spacing:0;margin-left:12px}
.page{background:white;overflow:hidden;border:1px solid #dbe3ee;border-radius:13px;box-shadow:0 4px 18px #16396c05}
section{align-items:stretch;gap:0}.info{background:#f2f6ff;padding:25px 27px;width:335px;border-right:1px solid #d6e1fa;flex-shrink:0}
.info select{width:100%;font-size:14px;background:#fff;border-color:#c8d8ee}.bit{gap:15px;align-items:baseline;margin:24px 0 4px;color:#204eae}
.bit strong{font:600 44px/1.15 ui-monospace,Consolas,monospace;letter-spacing:-2.5px}.bit span{display:flex;gap:3px}.bit b{display:block;font:600 15px/28px ui-monospace,Consolas,monospace;cursor:pointer;text-align:center;background:#fff;color:#6e83ac;border:1px solid #d5e0ec;border-radius:5px;width:22px}.bit button{padding:0;border:0;box-shadow:none}.bit .on{background:#2355bf;border-color:#2355bf;color:#fff}
h2{font-size:20px;margin:9px 0 6px;letter-spacing:-.4px}.info p{font-size:14px;color:#4c6485;min-height:72px}.sep{height:1px;background:#d2def3;margin:21px 0 18px}.info small,.about,footer,details p{color:#5b6b84;font-size:13px}.info small{display:block}.picker{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:5px;margin:13px 0 18px}
.picker button{border-radius:4px;padding:5px 0;font:13px/18px ui-monospace,Consolas,monospace;background:#fff;color:#325184;border-color:#d4dff2}
.picker button:hover{border-color:#7c9ed9}.picker .sel{background:#1d4db6;color:white;border-color:#1d4db6}
.story{flex-grow:1;min-width:0;padding:25px 30px 4px}.top{justify-content:space-between}.switch{gap:1px;padding:3px;background:#eff2f7;border-radius:8px}
.switch button{border:0;background:none;box-shadow:none;color:#4e6079;padding:7px 15px}.switch button.sel{background:white;color:#1d4db6;font-weight:600;box-shadow:0 1px 5px #142a421a;border-radius:6px}
.key{font-size:13px;color:#546681}.key select{max-width:200px}.line{justify-content:space-between;border-bottom:1px solid #dde5f0;font-size:12px;color:#62738e;padding:12px 0 13px}
.row{padding:17px 0;border-bottom:1px solid #e4e9f1;gap:15px}.row:last-child{border-bottom:none}.name{width:158px;display:grid;gap:3px;flex-shrink:0}.name strong{font-size:15px;font-weight:600}
.name select{font-size:12px;padding:0;border:0;border-radius:0;color:#526684;box-shadow:none;background:none;max-width:156px}
.scale{flex:1;min-width:40px}.bar{position:relative;background:#edf1f6;height:7px;border-radius:3px;margin:11px 0 7px}.bar i{position:absolute;top:0;bottom:0;left:0;background:#396acd;border-radius:3px}
.bar b{width:2px;background:#283d5a;position:absolute;height:17px;bottom:-5px}.scale small{font-size:12px;color:#697b92}.vals{width:107px;text-align:right;flex-shrink:0;line-height:1.4}
.vals strong{font:600 23px/1.15 Arial,sans-serif;letter-spacing:-.8px;color:#163f9a}.vals small{display:block;font-size:12px}.up{color:#096a5a}.down{color:#935226}
.about{background:#fbfcfe;border-top:1px solid #e0e6ef;display:block;padding:14px 26px}.about strong{color:#214aa4;font-weight:600}
footer{margin:18px 3px 0}details{margin-top:8px}summary{font-weight:600;color:#243e64}details p{margin:8px 0;max-width:910px}
#note{background:#e7f2fc;color:#163e87;padding:10px 14px;border-radius:8px;margin-bottom:12px;font-size:14px}#note:empty{display:none}
@media(max-width:960px){.info{width:286px;padding:22px 18px}.story{padding:22px 20px 4px}.key select{max-width:110px}.name{width:136px}.name select{max-width:136px}.switch button{padding:7px 9px}.row{gap:12px}}
@media(max-width:795px){section{display:block}.info{width:auto;border:0;border-bottom:1px solid #d6e1fa}.bit{margin:12px 0 4px}.bit strong{font-size:36px}.info p{min-height:0}.sep,.picker,.info small:last-child{display:none}.info small{margin-top:10px}.page{border-radius:9px}main{padding-top:18px}nav{height:55px}h1{font-size:20px}h1 span{display:none}.head{flex-wrap:wrap;gap:8px;margin-bottom:12px}.line{gap:3px;flex-wrap:wrap}.top{flex-wrap:wrap;gap:8px}.key select{max-width:195px}.row{gap:8px}.name{width:123px}.name select{max-width:123px}.story{padding:16px 14px 4px}.vals{width:85px}.vals strong{font-size:20px}.scale small,.vals small{font-size:11px}.about{padding:14px}nav small{font-size:11px}nav{gap:6px}nav strong{font-size:16px}.act button,label.btn{font-size:12px;padding:6px 9px}}
#batch:empty{display:none}#batch{background:white;border-radius:12px;border:1px solid #d9e3ee;margin:0 0 18px;padding:19px 24px}
.bl-top,.bl-select,.bnav,.tline,.bdl{display:flex;align-items:center;gap:10px}.bl-top,.bdl{flex-wrap:wrap;justify-content:space-between}.bl-top h2{font-size:18px;margin:0}
.bl-top small,.tline,.bdl{font-size:13px;color:#516781}.tline{justify-content:space-between;margin:14px 0;flex-wrap:wrap}
.bl-hex{font:13px ui-monospace,monospace;display:flex;gap:3px;align-items:center;flex-wrap:wrap}.bl-hex span{background:#eff3f8;color:#275598;padding:2px 4px;border-radius:4px}
.blist{display:grid;gap:7px;grid-template-columns:repeat(8,minmax(0,1fr))}.blist button{text-align:left;padding:8px 9px;transition:border-color .15s}
.blist button.sel{border-color:#2153bc;background:#eef4ff}.blist b{display:block;font:600 18px/1.4 Arial,sans-serif;color:#143e89}
.blist button div{display:flex;flex-wrap:wrap;gap:0 4px;justify-content:space-between;font-weight:600;font-size:12px}.blist small{font-weight:400;color:#526885;font-size:12px}
.blist i{height:4px;background:#dfe6f2;display:block;margin:4px 0 1px;border-radius:3px}.blist em{display:block;height:100%;border-radius:3px;background:#4474d9}
.bdl{margin:12px 0 0;font-size:12px}.bdl button{border:0;box-shadow:none;padding:0;color:#2253b5}
@media(max-width:885px){.blist{grid-template-columns:repeat(4,minmax(0,1fr))}#batch{padding:14px}.bl-top,.bnav{gap:6px}.bnav select{max-width:260px}}
@media(max-width:495px){.blist{gap:4px}.blist b{font-size:15px}.blist button{padding:7px 5px}.blist button div{display:block;font-size:11px}.blist small{display:block;font-size:11px}.bl-top small{font-size:12px}.bl-hex{font-size:11px}.bnav select{max-width:230px}}
.new-facts{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin:10px 0 0}.new-facts small{color:#63588b;font-size:12px}.new-facts button{color:#594893;font-size:13px;border-color:#d4cee7;background:#faf9ff}#steps button[data-h="3"]{color:#6145a8}#steps button[data-h="3"].sel{background:#6243a9;color:white}
#rows.pulses .row{padding:13px 0}#rows.pulses .bar i,#batch.pulses .blist em{background:#7954bf}.pulses .vals strong,#batch.pulses .blist b{color:#603e9c}.pulses .name small{font-size:11.5px;line-height:1.5;color:#5e728f}#batch.pulses .blist button.sel{background:#f4f0fd;border-color:#6344ac}
@media(max-width:1140px){.top{flex-wrap:wrap;gap:10px}.switch button{padding:6px 10px}.key select{max-width:160px}}
@media(max-width:470px){.switch button{padding:6px 7px;font-size:12px}.new-facts{gap:6px}.pulses .name small{font-size:10.5px}}

#phase:not([hidden]){display:flex;justify-content:space-between;align-items:center;gap:8px;padding:10px 12px;background:#edf4ff;color:#264d89;font-size:12px;border-radius:6px;margin-top:13px}
#phase label{display:flex;align-items:center;gap:5px;flex-shrink:0;cursor:pointer;font-size:13px;font-weight:600}
#phase input{accent-color:#214dba;width:16px;height:16px;margin:0}
#phase span{color:#526783}#alt-name{font-size:13px;color:#294674}
@media(max-width:795px){#phase:not([hidden]){flex-wrap:wrap}}
</style>
<header><nav><strong><svg viewBox="0 0 30 30" aria-hidden="true"><rect width="30" height="30" rx="8" fill="#204fb9"/><path d="M6 12v7m6-13v18m6-15v12m6-9v6" fill="none" stroke="white" stroke-width="2.6" stroke-linecap="round"/></svg>QuantLLM</strong> / 单词接收端<small>离线 · 2026.09 词典</small></nav></header>
<main>
<div class="head"><h1><b id="topic">读一个行为词</b><span>32 个词　·　66 题与 6 道追加题</span></h1><div class="act"><button id="open">读 .w16 或 .qlm</button><input type="file" id="file" hidden accept=".w16,.qlm"><button id="export">导出 66 项 CSV ↓</button></div></div>
<div id="note" role="status"></div>
<div id="batch"></div>
<div class="page">
<section>
<div class="info">
<select id="word" aria-label="选择行为词"></select>
<div class="bit"><strong id="code"></strong><span id="bits"></span></div>
<h2 id="title"></h2><p id="desc"></p>
<small id="count"></small>
<div class="sep"></div>
<small>换一个词，或点击上面的位来翻转</small>
<div class="picker" id="picker"></div>
<small>相邻编号没有大小关系。短名称来自历史样例，只说明常见情形。</small>
</div>
<div class="story">
<div class="top"><div class="switch" id="steps"></div><label class="key">对照<select id="compare"></select><span id="alt-name" hidden>同一词 · 原表</span></label></div>
<div id="phase" hidden><label><input type="checkbox" id="phase-toggle">按整点校准</label><span id="phase-note"></span></div>
<div class="line"><span id="window"></span><span>蓝条为词的概率　竖线为对照</span></div>
<div id="rows"></div>
</div>
</section>
<div class="about"><strong>怎么读</strong>　选择每行的小箭头可更换门槛。每组问题可以同时发生，概率不需要相加为 100%。相对波动比较未来和刚才一小时的强度，无法直接告诉你会不会超过某条价格警戒线。</div>
</div>
<footer>
将 10 字节的 .w16 文件拖进页面，一次读 16 个市场。单词只占 5 位。接收端预先存好 4,224 字节的概率表，另有界面、释义和对照均值。追加六题单独使用 384 字节的表。整点的前五分钟可改用 1,408 字节专表。三张表都已内置。这里不调用时序模型，也不读取未来行情。
<details><summary>这些概率从哪里来？</summary>
<p>先用 2026 年 9 月的开发行情学词。用同一批 63 个开发市场在 10 月和 11 月已结算的 1,106,028 条记录，按末词和真实结局拟合查表概率。每项用截距和 32 个词的独热指示做岭回归，截距不惩罚，正则系数 128。概率保留到万分之一。默认对照是汇集所有训练记录的发生率。</p>
<p>两个短窗紧跟截点。长窗先跳过五分钟，再取接下来一小时。读入单日 .qlm 时只用它最后五位，日期和市场只作标注。概率适用于这版词典的历史尺度，遇到行情变化可能失准。</p></details>
<details><summary>整点时可以换哪一张表？</summary>
<p>切到 5 分钟，在整点校准前后对照同一个词。整点表只取训练期 92,169 个整点的起报，按原表概率加 256 份先验。波动、成交和方向用相同门槛。勾选后竖线显示原表读数，导出只包括这 22 道短窗题。</p>
<p>报文的十个字节不含时间。未给时间时用勾选模拟整点，时间已知却不在整点则不能使用。短窗从截点立即起算，实际收报时可能已经开始，现场预报只判第 5 至 65 分钟。</p></details>
<details><summary>为什么发出后还能追加问题？</summary>
<p>我们给旧编号配了另一张 32 行 6 列的表。这六个问题没有参与词表训练，收件人只需在旧训练记录里数出新事件出现的次数，用同一套岭回归做平滑。一份旧报文就能查两张表。</p>
<p>跳过五分钟，将下一小时平分。波动集中指半小时的收益平方和严格大于另一半两倍。成交繁忙指笔数达到同样标准。先涨后跌要求前半净收益为正、后半为负，两段幅度都超过 8 月五分钟波动单位的 √6 倍。先跌后涨反之。两半也可能都不符合。</p>
<p>这些是条件概率，不能从一个词确定哪半小时一定更忙。没有交易输入时，收件人不能临时改变事件定义，除非有对应的训练记录并另做一张表。</p></details>
<details><summary>五类问题怎么定义？</summary>
<p>价格、金额和笔数先用市场各自的历史单位归一化。波动等于 15 秒对数收益的平方和开方。比较相对波动时，先除以所含五分钟格数的平方根，未来与前一小时两端各加 0.1 再相除。相对笔数用每五分钟均值，两端各加 0.2。</p>
<p>净位移为总对数收益除以（同期波动 + 0.1）。表中使用模型的浮点训练目标，平盘时加总微小残差可能为正，不能当作严格上涨概率。笔数相等时也有类似边界误差。主动净买为主动买卖额之差除以（总额 + 0.1）。单跳集中度为最大一次 15 秒绝对收益除以（同期波动 + 0.1），衡量波动是否集中在少数时刻，与跳幅有多大是两回事。</p></details>
</footer></main>
<script>
/*__PACKET__*/
</script>
<script>
"use strict";
const D=/*__READER__*/;
const $=id=>document.getElementById(id), pad=n=>String(n).padStart(2,"0"), code=n=>"W"+pad(n);
const view=new DataView(Uint8Array.from(atob(D.values),c=>c.charCodeAt(0)).buffer);
const E=D.extra,extra=new DataView(Uint8Array.from(atob(E.values),c=>c.charCodeAt(0)).buffer);
function value(j,k){
 if(k>=66)return j<0?E.prior[k-66]:extra.getUint16((j*6+k-66)*2,true);
 return j<0?D.prior[k]:view.getUint16((j*66+k)*2,true)
}
const hourView=new DataView(Uint8Array.from(atob(D.hour.values),c=>c.charCodeAt(0)).buffer);
let atHour=false,asOf=null;
const canRefine=()=>asOf===null||asOf%3600===0;
const refined=()=>h===0&&atHour&&canRefine();
const shortP=(j,k)=>hourView.getUint16(2*(22*j+k),true);
const pct=v=>(v/100).toFixed(2)+"%";
const types=["相对波动","相对成交笔数","净位移","主动净买占比","单跳集中度"];
const offsets=[0,8,13,16,19,22],picked=[3,10,14,17,20],horizon=[5,15,60];
let word=4,h=2,other=-1;
const options=D.words.map(([name],i)=>`<option value="${i}">${code(i)}　${name}</option>`).join("");
$("word").innerHTML=options;
$("compare").innerHTML='<option value="-1">训练均值</option>'+options;
$("picker").innerHTML=D.words.map(([name],i)=>`<button title="${name}" aria-label="${code(i)}" data-id="${i}">${pad(i)}</button>`).join("");
$("steps").innerHTML=[...horizon.map(n=>n+" 分钟"),"追加 6 题"].map((n,i)=>`<button data-h="${i}">${n}</button>`).join("");
function label(i,k){
 const v=+D.keys[k].split(">")[1];
 if(i===2&&v===0)return "大于 0 · 编码值";
 if(i===3&&v===0)return "大于 0 · 买方占优";
 return "大于 "+(i>=3?Math.round(v*100)+"%":v+(i<2?" 倍":""));
}
function draw(){
 const use=refined();
 $("phase").hidden=h!==0;
 $("phase-toggle").checked=use;
 $("phase-toggle").disabled=!canRefine();
 $("phase-note").textContent=!canRefine()?"这次截点不在整点，沿用原表。":use?(asOf===null?"模拟整点。":"整点。")+"训练期该词共 "+D.hour.freq[word].toLocaleString("en-US")+" 次，向原表收缩。":"只改紧接整点的五分钟，核对同一个词。";
 $("compare").hidden=use;
 $("alt-name").hidden=!use;
 $("rows").classList.toggle("pulses",h===3);
 $("export").textContent=use?"导出整点 22 项 CSV ↓":h===3?"导出 6 项 CSV ↓":"导出 66 项 CSV ↓";
 $("window").nextElementSibling.textContent=h===3?"紫条为词的概率　竖线为对照":"蓝条为词的概率　竖线为对照";
 $("window").textContent=use?"整点起始的 5 分钟 · 不留准备时间":h===3?"词表学完后，换张表再问一次":h===2?"截点后第 5 至 65 分钟":"紧接截点的 "+horizon[h]+" 分钟";
 $("steps").querySelectorAll("button").forEach((b,i)=>{b.classList.toggle("sel",i===h);b.setAttribute("aria-pressed",i===h)});
 if(h===3){
   $("rows").innerHTML=E.names.map((name,i)=>{
    const p=value(word,66+i),base=value(other,66+i),diff=p-base;
    const sub=["前半方差 > 后半两倍","后半方差 > 前半两倍","前半笔数 > 后半两倍","后半笔数 > 前半两倍","两段幅度均超过门槛","两段幅度均超过门槛"][i];
    return `<div class="row"><div class="name" title="${E.descriptions[i]}"><strong>${name}</strong><small>${sub}</small></div>
     <div class="scale"><div class="bar"><i style="width:${p/100}%"></i><b style="left:${base/100}%"></b></div><small>${use?"原表":other<0?"均值":code(other)} ${pct(base)}</small></div>
     <div class="vals"><strong>${pct(p)}</strong><small class="${diff>0?"up":diff<0?"down":""}">${diff>0?"+":""}${(diff/100).toFixed(2)} 个百分点</small></div></div>`
   }).join("");
   return;
 }
 $("rows").innerHTML=types.map((name,i)=>{
   const ix=picked[i]+h*22,p=use?shortP(word,ix):value(word,ix),base=value(use?word:other,ix),diff=p-base;
   const opts=Array.from({length:offsets[i+1]-offsets[i]},(_,j)=>j+offsets[i]).map(k=>`<option value="${k}" ${picked[i]===k?"selected":""}>${label(i,k)}</option>`).join("");
   return `<div class="row"><div class="name"><strong>${name}</strong><select aria-label="${name}门槛" data-k="${i}">${opts}</select></div>
   <div class="scale"><div class="bar"><i style="width:${p/100}%"></i><b style="left:${base/100}%"></b></div><small>${use?"原表":other<0?"均值":code(other)} ${pct(base)}</small></div>
   <div class="vals"><strong>${pct(p)}</strong><small class="${diff>0?"up":diff<0?"down":""}">${diff>0?"+":""}${(diff/100).toFixed(2)} 个百分点</small></div></div>`;
 }).join("");
}
function show(n,note=""){
 word=n;
 $("topic").textContent=packet?"读一批行为词":"读一个行为词";
 $("note").textContent=note;
 $("word").value=word;
 $("code").textContent=code(word);
 $("bits").innerHTML=word.toString(2).padStart(5,"0").split("").map((s,j)=>`<button aria-label="翻转第 ${j+1} 位" data-j="${j}"><b class="${+s?"on":""}">${s}</b></button>`).join("");
 $("title").textContent=D.words[word][0];$("desc").textContent=D.words[word][1];
 $("count").textContent="训练里出现 "+D.freq[word].toLocaleString("en-US")+" 次，占 "+(100*D.freq[word]/D.total).toFixed(2)+"%";
 $("picker").querySelectorAll("button").forEach((b,i)=>{b.classList.toggle("sel",i===word);b.setAttribute("aria-pressed",i===word)});
 draw();
}
function choose(n,note,stamp=null){
 asOf=stamp;
 if(packet){packet=null;$("batch").replaceChildren()}
 try{history.replaceState(null,"",(refined()?"#clock-":"#")+code(n))}catch{}
 show(n,note);
}
const assets="INJ IOST IOTA JASMY LDO LPT MAGIC MANA OP PORTAL ROSE RSR SKL SNX THETA XTZ".split(" ");
let packet=null,selected=0,metric=3;
const fullLabel=k=>{let i=offsets.findIndex(x=>x>k)-1;return types[i]+" "+label(i,k)};
function receive(blob,name,added=false,stamp=null){
 if(blob.length!==10)throw Error("一份 .w16 文件必须正好有十个字节。");
 const bits=Array.from(blob,n=>n.toString(2).padStart(8,"0")).join("");
 const ids=assets.map((a,i)=>parseInt(bits.slice(i*5,i*5+5),2));
 packet={blob,ids,name};atHour=false;asOf=stamp;
 selected=0;h=added?3:2;metric=added?22:3;
 const ref=(added?"#new-":"#batch-")+QPacket.hex(blob)+(stamp===null?"":"-"+stamp);
 try{history.replaceState(null,"",ref)}catch{}
 selectAsset(0);
}
function selectAsset(i){
 const more=metric>=22;
 selected=i;h=more?3:2;
 if(!more)picked[offsets.findIndex(x=>x>metric)-1]=metric;
 $("batch").classList.toggle("pulses",more);
 show(packet.ids[i],packet.name+"　·　"+assets[i]+" / USDT　·　"+packet.ids[i].toString(2).padStart(5,"0"));
 const bars=packet.ids.map((n,j)=>{
  const v=value(n,metric+44);
  return `<button data-asset="${j}" class="${j===i?"sel":""}" aria-pressed="${j===i}" title="${D.words[n][0]}"><div>${assets[j]}<small>${code(n)}</small></div><b>${pct(v)}</b><i><em style="width:${v/100}%"></em></i></button>`
 }).join("");
 $("batch").innerHTML=`<div class="bl-top"><h2>${more?"同一份报文，换六个新问题":"十个字节，十六个市场"}</h2>
 <label class="bnav"><small>${more?"追加题":"长窗读数"}</small><select id="metric" aria-label="本批问题">${(more?E.names:Array.from({length:22},(_,j)=>fullLabel(j))).map((n,i)=>{const j=more?22+i:i;return `<option value="${j}" ${j===metric?"selected":""}>${n}</option>`}).join("")}</select></label></div>
 <div class="tline"><span class="bl-hex">${Array.from(packet.blob,x=>`<span>${x.toString(16).padStart(2,"0").toUpperCase()}</span>`).join("")}</span>
 <span>截点后第 5 至 65 分钟　·　训练均值 ${pct(value(-1,44+metric))}</span></div>
 <div class="blist">${bars}</div>
 <div class="new-facts"><button id="new-facts">${more?"← 原来 22 项":"换一张表，再问 6 题 →"}</button><small>${more?E.descriptions[metric-22]+"。384 字节新表，原报文未改。":"收件人换张表，就能问发报时没学过的问题。"}</small></div>
 <div class="bdl"><span>交易对顺序和词表预先约定，时间由发送方另行提供。</span><button id="all-csv">导出 16 × ${more?6:22} 项 CSV ↓</button></div>`;
 $("new-facts").onclick=()=>{metric=more?3:22;selectAsset(selected)};
 $("metric").onchange=e=>{metric=+e.target.value;selectAsset(selected);$("metric").focus()};
 $("all-csv").onclick=()=>{
  const rows=assets.flatMap((a,j)=>(more?E.names:D.keys.slice(44)).map((k,i)=>[a,code(packet.ids[j]),60,5,k,(value(packet.ids[j],i+(more?66:44))/10000).toFixed(4),(value(-1,i+(more?66:44))/10000).toFixed(4)].join(",")));
  QPacket.download(new TextEncoder().encode(["asset,word,minutes,delay_minutes,event,probability,mean",...rows].join("\r\n")+"\r\n"),more?"16-markets-6-events.csv":"16-markets-22-events.csv")
 };
}
$("batch").onclick=e=>{const b=e.target.closest("button[data-asset]");if(b&&packet)selectAsset(+b.dataset.asset)};
function readHash(){
 const m=location.hash.match(/^#(?:clock-)?W([0-9]{1,2})$/i),m2=location.hash.match(/^#(?:batch|new)-([0-9a-f]{20})(?:-([0-9]{10}))?$/i);
 if(m2)return receive(new Uint8Array(m2[1].match(/../g).map(k=>parseInt(k,16))),"收到 10 字节",location.hash.startsWith("#new-"),m2[2]?Number(m2[2]):null);
 asOf=null;atHour=location.hash.startsWith("#clock-");h=atHour?0:2;
 if(atHour)picked[0]=4;
 packet=null;$("batch").replaceChildren();show(m&&+m[1]<32?+m[1]:4)
}
window.addEventListener("hashchange",readHash);
$("word").onchange=e=>choose(+e.target.value);
$("picker").onclick=e=>{if(e.target.dataset.id!==undefined)choose(+e.target.dataset.id)};
$("bits").onclick=e=>{const b=e.target.closest("button");if(b)choose(word^(16>>+b.dataset.j))};
$("steps").onclick=e=>{if(e.target.dataset.h!==undefined){const next=+e.target.dataset.h;if(packet&&next===3&&metric<22){metric=22;selectAsset(selected)}else if(packet&&next===2&&metric>=22){metric=3;selectAsset(selected)}else{h=next;draw()}}};
$("phase-toggle").onchange=e=>{
 atHour=e.target.checked&&canRefine();
 if(!packet&&asOf===null){try{history.replaceState(null,"",(atHour?"#clock-":"#")+code(word))}catch{}}
 draw();
};
$("compare").onchange=e=>{other=+e.target.value;draw()};
$("rows").onchange=e=>{const i=+e.target.dataset.k;picked[i]=+e.target.value;draw();$("rows").querySelectorAll("select")[i].focus()};
$("export").onclick=()=>{
 if(refined()){
  const data=D.keys.slice(0,22).map((s,j)=>[code(word),5,0,s,(shortP(word,j)/10000).toFixed(4),(value(word,j)/10000).toFixed(4)].join(","));
  return QPacket.download(new TextEncoder().encode(["word,minutes,delay_minutes,event,top_of_hour,original",...data].join("\r\n")+"\r\n"),code(word)+"-hour-5m.csv");
 }
 const rows=(h===3?E.names:D.keys).map((s,j)=>{const i=h===3?66+j:j;return [code(word),i>=44?60:horizon[Math.floor(i/22)],i>=44?5:0,s,(value(word,i)/10000).toFixed(4),other<0?"mean":code(other),(value(other,i)/10000).toFixed(4)].join(",")});
 QPacket.download(new TextEncoder().encode(["word,minutes,delay_minutes,event,probability,reference,reference_probability",...rows].join("\r\n")+"\r\n"),code(word)+(h===3?"-new-6.csv":"-66.csv"))
};
async function load(file){
 if(!file)return;
 try{
  const blob=new Uint8Array(await file.arrayBuffer());
  if(file.name.toLowerCase().endsWith(".w16")){
   const m=file.name.match(/^(\d{10})\.w16$/i);
   return receive(blob,m?new Date(Number(m[1])*1000).toISOString().slice(0,16).replace("T"," ")+" UTC（按文件名）":file.name,false,m?Number(m[1]):null)
  }
  const p=QPacket.unpack(blob);
  if(p.format!=="QLM1")throw Error("去词文件里没有行为词。请使用含 W 的 .qlm 文件。");
  choose(p.tokens.at(-1)[3],p.asset+"　"+new Date(p.t*1000).toISOString().slice(0,16).replace("T"," ")+" UTC　仅使用最后一组的 W。",p.t);
 }catch(e){$("note").textContent=e.message}
}
$("open").onclick=()=>$("file").click();
$("file").onchange=e=>{load(e.target.files[0]);e.target.value=""};
window.ondragover=e=>e.preventDefault();
window.ondrop=e=>{e.preventDefault();load(e.dataTransfer.files[0])};
readHash();
</script></html>
