<!doctype html>
<html lang="zh-Hans"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QuantLLM · 四个月的市场记录</title>
<style>
*{box-sizing:border-box}html{background:#f4f6fb;color:#152243;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
body{max-width:1040px;margin:auto;padding:26px 28px}
header,section>div,.line{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{padding:0 0 18px;border-bottom:1px solid #d7deef;font-size:14px}
.brand{font-size:18px;letter-spacing:-.4px;font-weight:740;display:flex;align-items:center;gap:9px}
.brand svg{background:#172444;border-radius:8px;padding:4px}
header span{color:#596688}h1{margin:25px 0 0;letter-spacing:-1px;font-size:28px}p{color:#566689;margin:5px 0 18px;font-size:13.5px}small{color:#637294;font-size:13px}
button,label.file,select,input{border:1px solid #d9e1ef;padding:6px 12px;font:inherit;font-size:14px;border-radius:7px;color:inherit;background:white;cursor:pointer;min-height:36px}
button:hover,label.file:hover,select:hover{border-color:#687dea;color:#3855da}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(310px,35%);gap:14px}
section{background:#fff;border:1px solid #dfe5f1;border-radius:13px;padding:22px}
h2{font-size:16px;margin:0}output{display:block}#summary{margin-bottom:15px}#summary :is(b,span){display:block}#summary b{font-size:21px;font-weight:630}#summary span{font-size:12px;color:#6a7894}
#current{padding:4px 0 10px;color:#344fd5;font-weight:670;font-size:31px;line-height:1.4}#time{font-size:14px}#seek{accent-color:#364fda;min-height:21px;padding:0;margin:6px 0;width:100%}
#trail{display:grid;grid-template-columns:repeat(12,1fr);gap:4px;margin-top:14px;min-width:0}
#trail button{display:flex;align-items:center;justify-content:flex-end;gap:6px;flex-direction:column;min-height:101px;font:11px/1.2 ui-monospace,monospace;padding:7px 0;min-width:0;background:#f6f8fd;color:#58698d;border-color:#edf1fa}
#trail button[aria-pressed=true]{color:#2748c8;background:#ebf0ff;border-color:#3750db}
#trail i{display:block;width:52%;border-radius:3px 3px 0 0;background:#9babe0}
#trail button[aria-pressed=true] i{background:#3a53db}
#trail button:hover{border-color:#8692c7}
#trail b{font-size:12px}
#ask{max-width:100%;font-size:14px}#guide{min-height:43px}.sep{margin:20px 0;border-top:1px solid #e1e7f3}
#record{padding:11px 15px;background:#f4f6fb;border-radius:8px;color:#526381;font-size:13px}
#answer{font-size:14px;font-weight:600;color:#08785c}
#table{width:100%;border-collapse:collapse;font-size:13px;margin-top:10px}
td,th{padding:7px 0;text-align:right;border-bottom:1px solid #edf1f9}td:first-child,th:first-child{text-align:left}th{color:#647292;font-weight:500}td:last-child,th:last-child{min-width:36px;padding-left:7px}#months button{font-size:12px;padding:3px 9px;min-height:25px}#months button[aria-pressed=true]{color:#314cc7;background:#e8eeff;border-color:#bac9ff}
#table td button{min-height:18px;padding:0 2px;border:0;font-size:13px;color:inherit}
#table tr.mark{color:#294ac9;background:#eef3ff}#table td span{display:block;height:4px;background:#e4e9f8;border-radius:2px}
#table td i{display:block;height:4px;background:#607bed;border-radius:2px}
#numbers{font-size:13px;color:#5c6b8d}#proof{font-size:14px}#brier{color:#18386c}
#pick{display:block;position:absolute;opacity:0;width:1px;height:1px;padding:0;min-height:1px}
#pick:focus-visible+label{outline:3px solid #496cf1}
.file{white-space:nowrap}#file-error{color:#b44d32}
footer{padding-top:18px;color:#60708d;font-size:13px}
body.drag section{border-color:#496cf1}
@media(max-width:815px){main{grid-template-columns:1fr}body{padding:16px}section{padding:16px}#trail{grid-template-columns:repeat(6,1fr)}#trail button{min-height:75px}h1{font-size:23px}#summary{gap:18px}}
</style>
</head>
<body>
<header>
<div class="brand"><svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-linecap="round" stroke-width="2"><path d="M3 11v2m4-6v9m5-13v18m5-15v10m4-6v4"/></svg>QuantLLM <span>／</span> <span>行情档案</span></div>
<div class="line"><button id="export">下载行为档</button><input id="pick" type="file" accept=".y22,.q22"><label class="file" for="pick">读入档案或结局</label></div>
</header>
<h1>一张词表，四个月的预报</h1>
<p>2026 年 7 月固定版本。每个整点只读已经发生的成交，留五分钟，再预测一小时。以下为 8–11 月的历史回放，时间均为北京时间。</p>
<div id="summary" class="line"></div>
<main>
<section>
<div><select id="asset" aria-label="交易对"></select><div class="line"><button id="prev" aria-label="上个时点">‹</button><strong id="time"></strong><button id="next" aria-label="下个时点">›</button></div></div>
<div id="months" class="line" style="margin-top:12px;justify-content:start;gap:7px"></div>
<div id="trail"></div>
<input id="seek" type="range" value="0" min="0" aria-label="选择一个整点">
<p id="guide"></p>
<div class="sep"></div>
<div><select id="ask" aria-label="想问的问题"></select><span id="answer"></span></div>
<div><output id="current"></output><button id="change">换一个时点</button></div>
<p id="intro"></p><div id="record"></div>
<div class="sep"></div>
<div id="proof"><b>整本档案核验</b><output id="brier"></output></div>
<p id="numbers"></p><p id="file-error" role="alert"></p>
</section>
<section>
<div><h2>同一个编号的其他读数</h2><small id="word"></small></div>
<table id="table"><thead><tr><th>可点选</th><th style="width:18%"></th><th>概率</th><th>实际</th></tr></thead><tbody></tbody></table>
</section>
</main>
<footer>高润宇　·　北京大学《量化交易系统原理与实现》　·　文件可离线使用。换入其他版本的 .q22 比较，拖入 market.y22 以后才可计算成绩。仅供研究。</footer>
<script>
__READER__
const init="__ARCHIVE__";
const get=id=>document.getElementById(id),write=(id,x)=>{get(id).textContent=x},fmt=n=>n.toLocaleString("en-US");
const pct=x=>(100*x).toFixed(2)+"%";
const when=t=>new Date(1000*(t+28800)).toISOString().slice(5,16).replace("T"," ");
const guide=["每五分钟波动的均方根相对过去一小时的比值。两端各加 0.1 个当地单位，极静时放大也未必超过绝对警戒线。",
 "平均每五分钟笔数相对过去一小时的比值。两端各加 0.2 个当地单位。","净收益除以本段波动加 0.1 个当地单位。门槛为零时，平盘与下跌都未通过。",
 "主动买卖的成交额之差除以总额加 0.1 个当地单位。","最大单段十五秒价格变化的绝对值，除以本段波动加 0.1 个当地单位。"];
let h,y=null,stats=null,j=4;
function start(src){
 const w=Q22.open(src);
 if(!h||h.id!==w.id)y=null;
 h=w;
 get("asset").replaceChildren(...h.series.map((r,i)=>new Option(r.asset+" / USDT",i)));
 get("ask").replaceChildren(...h.meta.fields.map((v,k)=>new Option(Q22.task(h.meta,k),k)));
 get("summary").innerHTML=[["有结果的交易对",h.series.length],["市场小时",fmt(h.n)],["可读概率",fmt(h.n*22)],["每条记录",h.w+" 位"],["含目录与表",fmt(h.file.length)+" B"]].map(([k,n])=>"<div><span>"+k+"</span><b>"+n+"</b></div>").join("");
 get("seek").value=h.hours.indexOf(h.meta.months.at(-1)[0]);count();
}
function count(){
 stats=y?Q22.score(h,y):null;
 write("brier",stats?"五类等权 Brier　"+stats.score.toFixed(8):"尚未读入结局");
 write("numbers",stats?"从每个编号读出 22 个概率，与每个 0 或 1 比较后计算均方差。先按同类问题平均，再令五类等权，越小越好。":"当前档案只有交易对、时间索引、编号和概率表。可把它交给别人任意抽查，真实结局另存。");
 paint();
}
function paint(){
 const a=h.series[+get("asset").value];
 get("seek").max=a.n-1;
 const t=+get("seek").value,pos=a.begin+t,c=h.words[pos],name=h.meta.arm+(h.w===5?"":"·")+String(c).padStart(2,"0"),hour=h.hours[t];
 write("time",when(hour));get("ask").value=j;
 get("prev").disabled=!t;get("next").disabled=t+1>=a.n;
 get("trail").replaceChildren();
 get("months").replaceChildren(...h.meta.months.map(([start,n])=>{
 const btn=document.createElement("button");btn.textContent=new Date(start*1000).getUTCMonth()+1+" 月起点";
 btn.ariaPressed=String(start<=hour&&hour<start+n*3600);btn.onclick=()=>jump(h.hours.indexOf(start));return btn}));
 const b=Math.max(0,t-11);
 for(let k=b;k<=t;k++){
   const v=h.words[a.begin+k],btn=document.createElement("button");
   btn.innerHTML="<b>"+String(v).padStart(2,"0")+"</b><i style='height:"+Math.round(46*h.table[v][j]+1)+"px'></i>"+when(h.hours[k]).slice(-5);
   btn.ariaPressed=String(k===t);btn.title=when(h.hours[k])+"  "+pct(h.table[v][j]);
   btn.onclick=()=>jump(k);get("trail").append(btn);
 }
 write("guide","柱高是下方问题在各整点的预报概率，柱顶为编号。当前目标从 "+when(hour+300)+" 至 "+when(hour+3900)+"。归档按 UTC 月份，跨月整点略过。");
 write("word",name);write("current",pct(h.table[c][j]));
 const out=k=>y?((y[pos]>>k)&1?"是":"否"):"—";
 write("answer",y?"真实发生　"+out(j):"实际待核对");
 write("intro",guide[Q22.type(j)]+(stats?" 此题全档 Brier 为 "+stats.by[j].toFixed(6)+"。":""));
 write("record","第 "+fmt(pos+1)+" 条　"+c.toString(2).padStart(h.w,"0")+" → "+name+" → 查表第 "+(c+1)+" 行，第 "+(j+1)+" 列。");
 const body=get("table").tBodies[0];
 body.replaceChildren(...h.table[c].map((p,k)=>{
   const tr=document.createElement("tr");
   if(k===j)tr.className="mark";
   tr.innerHTML="<td><button></button></td><td><span><i style='width:"+p*100+"%'></i></span></td><td>"+pct(p)+"</td><td>"+out(k)+"</td>";
   tr.querySelector("button").textContent=Q22.task(h.meta,k);
   tr.onclick=()=>{j=k;paint()};return tr;
 }));
}
function jump(k){get("seek").value=k;paint()}
get("seek").oninput=paint;get("asset").onchange=paint;get("ask").onchange=e=>{j=+e.target.value;paint()};
get("prev").onclick=()=>jump(+get("seek").value-1);
get("next").onclick=()=>jump(+get("seek").value+1);
get("change").onclick=()=>jump(Math.floor(Math.random()*h.series[+get("asset").value].n));
get("export").onclick=()=>{
 const e=document.createElement("a");
 e.href=URL.createObjectURL(new Blob([h.file]));e.download=h.meta.arm+".q22";e.click();
 setTimeout(()=>URL.revokeObjectURL(e.href),5000);
};
async function load(f){
 if(!f)return;
 try{
   const a=await f.arrayBuffer();write("file-error","");
   if(f.name.toLowerCase().endsWith(".y22")){y=Q22.actual(a,h);count()}
   else{const market=get("asset").value,t=get("seek").value;start(a);get("asset").value=market;get("seek").max=h.series[+market].n-1;jump(t)}
 }catch(e){write("file-error",e.message)}
}
get("pick").onchange=e=>{load(e.target.files[0]);e.target.value=""};
document.ondragover=e=>{e.preventDefault();document.body.classList.add("drag")};
document.ondragleave=()=>document.body.classList.remove("drag");
document.ondrop=e=>{e.preventDefault();document.body.classList.remove("drag");load(e.dataTransfer.files[0])};
start(init);
</script></body></html>
