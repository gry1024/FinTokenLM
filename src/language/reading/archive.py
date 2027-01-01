"""Score the December reference overlay on the seven historic issue rounds."""
from pathlib import Path
import json,sys
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from language.reading import freeze,peers
from language.reading.live import ORIGINS
from language.deploy.read import compare,ARMS

LABELS = ("逐词续写，加 W","逐词续写，去词","直接读 I/P/D/W","直接读连续成交 X","直接读分钟 K 线")


def archive():
    tables = freeze.fit(),peers.fit()
    folder = freeze.ROOT/"data/live"
    batches = []
    for t in ORIGINS:
        with np.load(folder/"language"/"pred"/f"{t}.npz") as pack:
            a = freeze.apply(tables[0],pack)
            b = peers.apply(tables[1],pack)
        actual = json.loads((folder/"actual"/f"{t}.json").read_text())
        rows = [dict(x, **y, y_bp=rv) for x,y,rv in zip(a,b,actual["rv"])]
        batches.append(dict(t=t,rows=rows))
    return compare(batches)


if __name__=="__main__":
    stats = archive()
    if "--json" in sys.argv:
        print(json.dumps(stats,indent=2,allow_nan=False))
    else:
        print("| 读法 | 覆盖条数 | 平均宽度 | 区间分数 | 越线 Brier |")
        print("|---|---:|---:|---:|---:|")
        for arm,label in zip(ARMS,LABELS):
            pairs = []
            for name,fmt in (("covered","d"),("width",".3f"),("score",".3f"),("brier",".6f")):
                pairs.append(" → ".join(format(stats[arm+s][name],fmt) for s in ("","_adj")))
            print("| "+" | ".join([label]+pairs)+" |")

