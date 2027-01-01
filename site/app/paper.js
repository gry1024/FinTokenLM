/* A local reading view for the original Markdown. Every source remains a file. */
(()=>{
  "use strict";
  const {S,$,$$,esc,ic,link,tip,action,notify,popup}=Q;
  const start="README.md";
  const names={
    "README.md":"研究报告",
    "docs/课堂演示.md":"现场演示",
    "docs/实验索引.md":"实验索引",
    "docs/复现路线.md":"复现路线"
  };
  const hot=[start,"docs/课堂演示.md","docs/实验索引.md","docs/复现路线.md","docs/研究脉络.md","experiments/meaning/README.md","experiments/meaning/revision/README.md","experiments/alphabet/README.md","src/language/reading/README.md","docs/本机工作台.md"];
  const pathFor=(file,part)=>link("paper",{file:file===start?null:file,section:part||null});
  const normalize=(k)=>k.normalize("NFKC").toLowerCase().replace(/[\p{P}\p{Z}\p{S}]/gu,"");
  function patch(body,file,books){
    const root=new URL("./",document.baseURI).href;
    const prefix=new URL(file,root).href;
    for(const a of $$("a[href],img[src]",body)){
      const attr=a.tagName==="IMG"?"src":"href";
      const value=a.getAttribute(attr);
      let u;
      try{u=new URL(value,prefix)}catch{a.removeAttribute(attr);continue}
      if(!u.href.startsWith(root)){
        if(attr==="src"||!["https:","http:","mailto:"].includes(u.protocol))a.removeAttribute(attr);
        else {a.target="_blank";a.rel="noopener noreferrer";}
        continue
      }
      const fileName=decodeURIComponent(u.href.split("#")[0].split("?")[0].slice(root.length));
      if(fileName in books&&attr==="href")a.href=pathFor(fileName,decodeURIComponent(u.hash.slice(1)));
      else if(fileName==="index.html")a.href=u.hash||"#overview";
      else {
        a[attr]=u.href;
        if(attr==="href"){a.target="_blank";a.rel="noopener"}
        else {
          const open=document.createElement("button");
          open.className="paper-figure";
          open.setAttribute("aria-label","放大图片");
          a.replaceWith(open);open.append(a);
          open.onclick=()=>popup(a.alt||"图",`<img style="width:100%;display:block" src="${esc(u.href)}" alt="${esc(a.alt)}">`,{class:"paper-zoom"});
        }
      }
    }
    for(const t of $$("table",body)){
      const box=document.createElement("div");
      box.className="paper-table scroll";
      t.replaceWith(box);box.append(t);
    }
    for(const block of $$("pre",body)){
      const b=document.createElement("button");
      b.className="btn small paper-copy";
      b.innerHTML=ic("copy",14)+"复制";
      b.onclick=async()=>{
        try{
          await navigator.clipboard.writeText($("code",block)?.textContent||"");
          notify("已复制");
        }catch{const range=document.createRange();range.selectNodeContents($("code",block));getSelection().removeAllRanges();getSelection().addRange(range);notify("已选中，请按复制快捷键")}
      };
      block.prepend(b);
    }
  }
  function title(file,name){
    return `<a class="lnk" href="${pathFor(file)}">${esc(name)}</a>`
  }
  let index;
  async function docs(){
    if(!index)index=await S.file("papers");
    return index;
  }
  const loadText=x=>{
    const n=document.createElement("template");
    n.innerHTML=x;
    return n.content.textContent.replace(/\s+/g," ");
  }
  let search;
  action("paper-find",async()=>{
    if(!search){
      const all=await docs();
      const priority=k=>hot.includes(k)?hot.indexOf(k):(k.endsWith("README.md")?20:50);
      search=Object.keys(all).sort((a,b)=>priority(a)-priority(b)).map(k=>{
        const title=all[k].title;
        return {text:[k,title,loadText(all[k].html)].join(" "),
          html:`${ic("files",16)}<b>${esc(title)}</b><small>${esc(k)}</small>`,href:pathFor(k)};
      });
    }
    Q.pick("搜索报告与实验记录",search,"输入关键词、实验名称或文件路径");
  });
  Q.views.paper=async (opt,host,valid)=>{
    const file=opt.file||start,books=await docs();
    if(!valid())return;
    const data=books[file];
    if(!data)throw Error("文档不存在，请先打开研究报告。");
    document.title=data.title+" · QuantLLM";
    const tabs=Object.entries(names).map(([f,name])=>`<a href="${pathFor(f)}" ${f===file?'aria-current="page"':""}>${name}</a>`).join("");
    host.innerHTML=`<div class="paper-main">
      <header class="between wrap paper-bar"><nav class="sig-tabs">${tabs}</nav>
        <div class="row"><button class="lnk" data-act="paper-find">${ic("search",15)}查文档</button>
        <a href="${esc(file)}" class="btn small" download>${ic("download",14)}Markdown</a></div></header>
      <div class="paper-layout">
        <article class="md-book" id="md-book"></article>
        <aside class="paper-aside"><div class="paper-location">${esc(file)}</div>
          <div class="paper-outline"></div>
          <div class="paper-deck">${title("docs/本机工作台.md","接入实时行情")}<a class="lnk" href="#signal">实测紧凑报文 ${ic("next",14)}</a><a class="lnk" href="#write">进入行为续写 ${ic("next",14)}</a></div>
        </aside>
      </div>
      <footer class="paper-end"><span>${esc(file)}　${Q.num(data.size)} B</span>
        <span ${tip(data.hash)}>SHA-256   ${data.hash.slice(0,14)}…</span>
        <button data-act="paper-home" class="lnk">回到文首 ${ic("up",13)}</button></footer>
      </div>`;
    const body=$("#md-book"),content=document.createElement("template");
    content.innerHTML=data.html;
    patch(content.content,file,books);
    body.append(content.content);
    const heads=$$("h2,h3",body),subs=heads.filter(x=>x.tagName==="H2");
    const outline=subs.length>=2?subs:heads;
    $(".paper-outline").innerHTML=outline.map(el=>`<a class="paper-jump" href="${pathFor(file,el.id)}">${esc(el.textContent)}</a>`).join("");
    const nav=$$(".paper-jump");
    const highlight=()=>{
      const n=Math.max(0,outline.filter(x=>x.getBoundingClientRect().top<=135).length-1);
      nav.forEach((a,i)=>a.classList.toggle("active",n===i));
    };
    document.addEventListener("scroll",highlight,{passive:true});
    Q.unmount=()=>document.removeEventListener("scroll",highlight);
    const chosen=opt.section&&$$("h1,h2,h3,h4,h5",body).find(x=>x.id===opt.section||normalize(x.textContent)===normalize(opt.section));
    if(chosen)chosen.scrollIntoView({block:"start"});else window.scrollTo(0,0);
    if(chosen)Promise.allSettled($$("img",body).map(img=>img.decode())).then(()=>{if(valid())chosen.scrollIntoView({block:"start"})});
    highlight();
  };
  action("paper-home",()=>window.scrollTo({top:0,behavior:"smooth"}));
})();
