"""One packet, selectable task and roster. Standard library only."""

from __future__ import annotations
import argparse, json, sys, struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE) / _sub)) if (Path(HERE) / _sub).is_dir() else None
import wire


def main():
    doc = json.loads((HERE / "packets.json").read_text())
    names = doc["markets"]
    parser = argparse.ArgumentParser(description="只看两家。先选题，到期后再揭晓。")
    parser.add_argument("method", choices=["local_W", *wire.LISTS])
    parser.add_argument("task", choices=doc["tasks"])
    parser.add_argument("--case", type=int, default=0, choices=range(len(doc["examples"])))
    parser.add_argument("--markets", nargs="+", choices=names)
    parser.add_argument("--settle", action="store_true")
    args = parser.parse_args()
    row = doc["examples"][args.case]
    allowed = (
        list(range(doc["private"]))
        if args.markets is None
        else [i for i, name in enumerate(names) if name in args.markets]
    )
    q = doc["tasks"].index(args.task)
    if len(allowed) < 2:
        parser.error("至少选择两家市场")
    mode = args.method
    packet = row[mode]
    print(row["issue_utc"], mode, args.task, "报文", packet)
    if mode == "local_W":
        data = (HERE / "local_W.u16").read_bytes()
        table = [
            [struct.unpack_from("<9H", data, 18 * (32 * i + k)) for k in range(32)]
            for i in range(len(names))
        ]
        ids = wire.unpack_ids(packet)
        picks = wire.pick(table, packet, q, allowed)
        for i in picks:
            print(names[i], f"W{ids[i]:02d}", f"{table[i][ids[i]][q] / 100:.2f}%")
    else:
        if mode == "RVonly" and q >= 3:
            parser.error("RVonly 只回答波动题")
        groups = wire.decode(mode, packet)
        order = groups[q // 3 if mode == "L" else q]
        picks = wire.choose(order, allowed)
        print("名单", *[names[i] for i in order])
        print("查看", *[names[i] for i in picks])
    if args.settle:
        ans = json.loads((HERE / "settled.json").read_text())[args.case]
        for i in picks:
            note = (
                f"{ans['previous_bp'][i]:.1f} → {ans['actual_bp'][i]:.1f} 基点，平滑比率 {ans['ratio'][i]:.2f}"
                if q < 3
                else ""
            )
            print(names[i], "命中" if ans["hit"][i][q] else "未命中", note)


if __name__ == "__main__":
    main()
