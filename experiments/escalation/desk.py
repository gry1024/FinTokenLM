"""Offline desk for one historical hour. Only Python's standard library is used."""
from array import array
from bisect import bisect_left,bisect_right
from datetime import datetime,timezone,timedelta
from pathlib import Path
import argparse,base64,gzip,json,os,sys

HERE=Path(__file__).resolve().parent
FIELD=Path(os.environ.get("QL_FIELD",HERE.parent))
CODE={"uint8":"B","uint32":"I","float32":"f","float64":"d"}


def column(archive,name):
    spec=archive["columns"][name]
    data=array(CODE[spec["dtype"]])
    data.frombytes(gzip.decompress(base64.b64decode(spec["bytes"])))
    if sys.byteorder!="little":
        data.byteswap()
    return data


def fees(hours):
    return 32+64+12*132*hours


def dispatch(times,names,book,rule,divisor):
    """No X or outcome input. Keep a per-market clock in this version."""
    cache={}
    def score(p,base,age):
        if rule=="risk":
            return p
        if rule=="disagree":
            return abs(p-base)
        return p*(1-p)/(fees(age) if rule=="cache" else 1)
    for t in times:
        roster=[]
        for a,(prob,base) in book[t].items():
            age=min(24,(t-cache.get(a,0))//3600)
            roster.append((a,prob,score(prob,base,age),age))
        roster.sort(key=lambda r:(-r[2],names[r[0]]))
        k=len(roster)//divisor
        for a,*_ in roster[:k]:
            cache[a]=t
    return roster,k


def run(args):
    when=datetime.fromisoformat(args.time)
    if when.tzinfo is None:
        when=when.replace(tzinfo=timezone.utc)
    when=when.astimezone(timezone.utc)
    first=when.replace(day=1,hour=0,minute=0,second=0,microsecond=0)
    t=int(when.timestamp())
    group=args.group
    path=FIELD/"data/proof/data"/(group+".js")
    src=path.read_text(encoding="utf8").strip()
    # The package is a JSON assignment, never executed as JS.
    archive=json.loads(src.split("=",1)[1].rstrip(";"))
    del src
    names=archive["assets"]
    time=column(archive,"t")
    start=bisect_left(time,int(first.timestamp()))
    stop=bisect_right(time,t)
    if stop==0 or time[stop-1]!=t or when.microsecond:
        raise SystemExit("这一个整点不在原来的考核时钟内。每月末日只到 UTC 22:00。")
    asset=column(archive,"asset")
    p=column(archive,"p__"+args.arm)
    base=column(archive,"p__base") if args.rule=="disagree" else p
    rows={}
    index={}
    for i in range(start,stop):
        rows.setdefault(time[i],{})[asset[i]]=(p[i],base[i])
        if time[i]==t:
            index[asset[i]]=i
    pending={}
    for r in json.loads((HERE/"records/pending.json").read_text())[group]:
        if r["t"] in rows:
            rows[r["t"]][r["asset"]]=(r["p__"+args.arm],r["p__base"])
            if r["t"]==t:
                pending[r["asset"]]=r
    board,k=dispatch(sorted(rows),names,rows,args.rule,args.divisor)
    total=sum(fees(z[3]) for z in board[:k])
    print(f"{when:%Y-%m-%d %H:%M} UTC   {group}   {args.arm}   {args.rule}")
    print(f"在报 {len(board)} 个市场，调阅 {k} 个，共 {total:,} 字节，含请求与回包头。")
    print("按当前短码排序，调阅列显示要补发的小时数。未入选者保留原判断。")
    # Only after ordering and billing do we unpack the archived continuous scores.
    opened=args.open or args.settle
    x=column(archive,"p__raw") if opened else None
    y=column(archive,"y") if args.settle else None
    losses=[]
    print("排名  市场         短码       调阅     字节"+("         最终" if opened else "")+
          ("    实测/线   20% 提醒" if args.settle else ""))
    for rank,(a,prob,_,hours) in enumerate(board,start=1):
        picked=rank<=k
        line=f"{rank:>3}   {names[a]:10} {prob:7.2%}  "
        line+=f"{hours:3} h   {fees(hours):6,}" if picked else "    —        —"
        if opened:
            final=prob
            if picked:
                final=x[index[a]] if a in index else pending[a]["p__raw"]
            line+=f"     {final:7.2%}"
        if args.settle:
            if a in index:
                rv=y[index[a]]
                losses.append(((prob-(rv>1))**2,(final-(rv>1))**2))
                line+=f"    {rv:6.3f}"
            else:
                line+="      待结"
            flag=lambda q:"报" if q>=.2 else "静"
            line+="   "+flag(prob)+" → "+flag(final)
        print(line)
    if args.settle:
        end=when+timedelta(minutes=65)
        print(f"实测从起报后五分钟开始，到 {end:%Y-%m-%d %H:%M} UTC。严格超过 1 算越线。")
        old,new=[sum(a)/len(a) for a in zip(*losses)]
        print(f"本轮 {len(losses)} 个已结算市场的 Brier   {old:.6f} → {new:.6f}")
    else:
        print("追加 --open 查看调阅结果，追加 --settle 核对实际行情。")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=["client","cohort","early"])
    p.add_argument("time",help="ISO time, e.g. 2025-08-01T14:00 (UTC default)")
    p.add_argument("--arm",choices=["word","base","ratio","shape"],default="word")
    p.add_argument("--rule",choices=["uncertain","risk","cache","disagree"],default="uncertain")
    p.add_argument("--divisor",type=int,choices=[4,8],default=8)
    p.add_argument("--open",action="store_true")
    p.add_argument("--settle",action="store_true")
    opts=p.parse_args()
    if opts.arm=="base" and opts.rule=="disagree":
        p.error("disagree 需要一个额外的短码模型")
    run(opts)
