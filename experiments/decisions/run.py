"""CPU-only replay. Read frozen field scores, write one self-contained result folder."""
from pathlib import Path
import os,sys,csv,gzip,json,argparse,resource
from collections import Counter
from dataclasses import fields
from contextlib import contextmanager
import io

os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
FIELD=next(p for p in (Path(os.environ.get("QL_FIELD",HERE)),*HERE.parents,
    *(r/"field" for r in HERE.parents)) if (p/"shift"/"source.py").is_file() and (p/"engine"/"market.py").is_file())
sys.path.insert(0,str(HERE.parents[1]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[1]) / _sub)) if (Path(HERE.parents[1]) / _sub).is_dir() else None
from decisions.policy import BACK,DAY
from decisions.episodes import Unit,Cases,Ticket
from decisions.tables import ALL,tables
sys.path.insert(0,str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
from shift.source import teams
from cohort.panel import periods


def save_csv(dest,rows):
    with dest.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


@contextmanager
def compressed(dest):
    with gzip.GzipFile(filename=str(dest),mode="wb",mtime=0) as gz:
        with io.TextIOWrapper(gz,encoding="utf8",newline="") as stream:
            yield stream


def save_tickets(dest,book):
    with compressed(dest) as f:
        writer=csv.writer(f)
        cols=[z.name for z in fields(Ticket)]
        writer.writerow(cols)
        for key in ALL:
            for r in book[key]:
                writer.writerow([getattr(r,c) for c in cols])


def rounded(x):
    if isinstance(x,list):
        return [rounded(v) for v in x]
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    return round(x,6) if isinstance(x,float) else x


def run(kind,dest):
    units={}
    cases=Cases()
    book={k:[] for k in ALL}
    parts={k:Counter() for k in ALL}
    dest.mkdir(parents=True,exist_ok=True)
    with compressed(dest/"clock.csv.gz") as stream:
        history=csv.writer(stream)
        history.writerow(("team","t","model","high","market","score"))
        for month in periods(kind):
            for team,data in teams(kind,month):
                if team not in units:
                    warm=int(data.t[0])+BACK*DAY
                    units[team]=Unit(team,data.assets,warm,cases)
                for batch in units[team].run(data,parts,history):
                    for k,row in batch.items():
                        book[k].append(row)
            print(kind,month,f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f} MiB",flush=True)
    data=tables(book,parts)
    save_tickets(dest/"tickets.csv.gz",book)
    for key,rows in data.items():
        save_csv(dest/(key+".csv"),rows)
    present=lambda r:r["mode"]=="reserve" or r["model"]=="T-W"
    small=dict(opportunity=[r for r in data["opportunity"] if r["model"]=="T-W"
                and (r["mode"]=="reserve" or r["when"]=="all")],sample=kind,version=1,roster=[u.assets.tolist() for u in units.values()],
          models=[r for r in data["performance"] if present(r)],
          losses=[r for r in data["missed"] if r["model"]=="T-W" and r["mode"]=="reserve"],
          paired=data["comparisons"],cases=list(cases.examples.values()))
    (dest/"desk.json").write_text(json.dumps(rounded(small),ensure_ascii=False,
                   allow_nan=False,separators=(",",":"))+"\n",encoding="utf8")
    print(small["models"][0],small["losses"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("sample",choices=("client","cohort","early"))
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    run(args.sample,args.out or HERE/"records"/args.sample)
