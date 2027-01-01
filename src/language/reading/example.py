"""Recreate one corrected interval from public histories and the 384 sorted endpoints."""
import argparse
from pathlib import Path
import json,sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from language.reading import ranks
from language.reading.read import panel
from engine.market import iso


def main():
    examples = json.loads((HERE/"examples.json").read_text(encoding="utf8"))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case",nargs="?",default="none_crossed",choices=list(examples["cohort"]))
    cli.add_argument("--group",default="cohort",choices=tuple(examples))
    args = cli.parse_args()
    row = examples[args.group][args.case]
    c,_,_,meta = panel(args.group)
    with np.load(HERE/(args.group+".npz")) as f:
        bins = f["ranks"][0]
    a = meta["assets"].index(row["asset"])
    i = np.flatnonzero((c["t"]==row["t"])&(c["asset"]==a))[0]
    day = row["t"]//86400*86400
    latest = np.searchsorted(c["t"],day-3900,side="right")-1
    curves = ranks.today(day,c["t"],c["asset"],c["high"],bins,len(meta["assets"]))
    table = curves[a,int(c["high"][i])]
    x = np.array(row["paths"])[None,:]
    p = (x>1).mean(axis=1)
    prob,levels = ranks.read(table[None],p)
    before = ranks.intervals(x,ranks.LEVELS,ordered=True)[0]
    after = ranks.intervals(x,levels,ordered=True)[0]
    print(row["asset"],row["utc"],"UTC，所有幅度按警戒线倍数。")
    print("最后一个进入校准的整点",iso(c["t"][latest]),"到期",iso(c["t"][latest]+3900))
    print("384 路中有",int((x>1).sum()),"条越线，原概率 %0.3f%%，校准后 %0.3f%%"%(100*p[0],100*prob[0]))
    print("原来 5%、95% 分位",before[:2].round(5),"，最大值",x.max())
    print("改取原分布第",np.round(100*levels[0,:2],2),"% 分位，区间",after[:2].round(5))
    print("后来真值",round(float(c["y"][i]),5),"真实 12 个强度档",row["true_i"])
    print("若提前知道这 12 个强度档，查表允许范围",np.round(row["true_i_range"],5))


if __name__=="__main__":
    main()

