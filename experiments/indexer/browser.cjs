// Smoke the actual front-end modules, then measure the interactive receiver.
"use strict";
const fs=require("node:fs"),path=require("node:path"),{gunzipSync}=require("node:zlib");
const root=process.env.QL_FIELD||path.resolve(__dirname,"..");
globalThis.QData={};
require(path.join(root,"site/app/packet.js"));
require(path.join(root,"site/data/streams.js"));
require("./search.js");
require("./records/look.js");
const read=k=>JSON.parse(gunzipSync(Buffer.from(QData[k],"base64")));
const {readers,overview}=read("look"),active=["W","IPD"];
const calls=[];
function start(){return [process.hrtime.bigint(),process.cpuUsage()];}
function stop(tag,t){
  const wall=Number(process.hrtime.bigint()-t[0])/1e6;
  const usage=process.cpuUsage(t[1]);
  calls.push({tag,cpu:(usage.user+usage.system)/1000,wall});
}
function summarize(tag){
  let rows=calls.filter(x=>x.tag===tag);
  const mid=k=>rows.map(x=>x[k]).sort((a,b)=>a-b)[Math.floor(rows.length/2)];
  return [tag,rows.length,mid("cpu").toFixed(3),mid("wall").toFixed(3)].join(",");
}
async function run(){
  let lib;
  for(let r=0;r<7;r++){
    const t=start();lib=await QIndex.open(QData.streams,readers);stop("open",t);
    for(const model of active){
      const t=start();QIndex.search(lib,"AB",{model});stop("first_"+model,t);
    }
  }
  const checks=[];
  const qs=["AB","BA","CD","DC","EF","FE"];
  for(let r=0;r<66;r++)for(const model of active){
    const t=start(),h=QIndex.search(lib,qs[r%6],{model,minutes:(1+Math.floor(r/6))*5});
    stop("change_"+model,t);
    if(Math.floor(r/6)===5)checks.push(h);
  }
  require("./records/proof.js");
  const audit=read("proof");
  for(const list of checks){
    const {model,pair}=list[0],rows=QIndex.verify(list,audit);
    const target=overview.main.find(z=>z.arm===model&&z.query===pair);
    const hits=rows.filter(r=>r.correct).length;
    if(hits!==target.hits||rows.length!==target.checked)throw Error(pair+" "+model+" expected "+target.hits+" got "+hits);
    console.log(pair,model,hits,rows.length);
  }
  const sheet=["operation,repeats,cpu_ms,wall_ms",...Array.from(new Set(calls.map(x=>x.tag)),summarize)].join("\n")+"\n";
  fs.writeFileSync(path.resolve(__dirname,"records/browser.csv"),sheet);
  console.log(sheet);
}
run().catch(err=>{console.error(err);process.exitCode=1;});
