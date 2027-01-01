"""From the supplied daily totals and 15-second tape. Standard library only."""
import argparse,csv,json,math
from pathlib import Path


def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def receipts(cells,speed):
    sold=net=0.
    mark=float(cells[0]["price"])
    for j,row in enumerate(cells):
        if j%20==0:
            ticket={"even":20.,"fast":30. if j<120 else 10.,
                    "slow":10. if j<120 else 30.}[speed]
        # Inventory expressed as USDT at the decision price.
        size=min(ticket,.01*float(row["active_sells"])*mark/float(row["high"]))
        sold+=size
        net+=size*float(row["close"])/mark*.9995
        ticket-=size
    return net,(240-sold)*float(cells[-1]["close"])/mark


def verify(root):
    doc=json.loads((root/"desk.json").read_text())
    days=read(root/"daily.csv")
    n=sum(int(r["n"]) for r in days)
    assert n==doc["orders"]
    for arm in doc["models"]:
        k=arm["arm"]
        avg=math.fsum(float(r[k]) for r in days)/n
        assert abs(avg-arm["adverse"])<1.e-6
        print(k,f"{avg:.6f} bp")
    raw=read(root/"cases15.csv")
    for i,case in enumerate(doc["cases"]):
        cells=raw[240*i:240*(i+1)]
        assert [int(r["end"]) for r in cells]==[case["t"]+315+15*j for j in range(240)]
        for key,arm in case["methods"].items():
            cash,rest=receipts(cells,arm["speed"])
            assert abs(cash-arm["net"])<1.e-5 and abs(rest-arm["residual"])<1.e-5
            assert abs((240-cash-rest)/240*1.e4-arm["loss"])<1.e-5
        print(case["asset"],case["utc"],"UTC",end="  ")
        for k in ("W","I"):
            cash=sum(x["cash"+k] for x in case["team"])
            mark=sum(x["left"+k] for x in case["team"])
            print("W" if k=="W" else "IPD",f"{cash:.2f} + {mark:.2f}",end="  ")
        print()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    verify(cli.parse_args().folder)
