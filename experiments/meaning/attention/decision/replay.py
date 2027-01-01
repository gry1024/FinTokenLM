"""Choose two names locally using an existing packet. Standard library only."""

from __future__ import annotations
import argparse
import base64
import json
from pathlib import Path
from random import Random
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE) / _sub)) if (Path(HERE) / _sub).is_dir() else None
from wire import choose


def from_table(doc, mode, col, eligible, seed):
    data = base64.b64decode(doc["tables"][mode])
    if mode != "U0":
        bits = int(doc["packets"][mode.removeprefix("U_")], 16)
    items = []
    for i in eligible:
        if mode == "U0":
            word = None
            row = i
        else:
            word = (bits >> (75 - 5 * i)) & 31
            row = word + (32 * i if mode.startswith("U_") else 0)
        value = struct.unpack_from("<H", data, 2 * (row * 9 + col))[0]
        items.append((i, word, value))
    Random(seed).shuffle(items)
    items.sort(key=lambda x: -x[2])
    return items[:2]


def main():
    doc = json.loads((HERE / "packet.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="固定历史报文，收件人选题和名单")
    parser.add_argument("mode", choices=(*doc["tables"], "L", "Q"))
    parser.add_argument("task", choices=doc["columns"])
    parser.add_argument("gate", type=int)
    parser.add_argument("--markets", nargs="+", choices=doc["roster"])
    parser.add_argument("--seed", type=int, default=302)
    parser.add_argument("--settle", action="store_true", help="选完再核对历史结果")
    args = parser.parse_args()
    if args.gate not in doc["columns"][args.task]:
        parser.error("该题可选门槛 " + str(doc["columns"][args.task]))
    col = 3 * list(doc["columns"]).index(args.task) + doc["columns"][args.task].index(args.gate)
    market = doc["roster"]
    eligible = [i for i, s in enumerate(market) if args.markets is None or s in args.markets]
    if len(eligible) < 2:
        parser.error("至少选择两家市场")
    mode = args.mode
    code = doc["packets"].get(mode.removeprefix("U_"), "")
    print("历史回放", doc["utc"], "  可查", len(eligible), "家")
    print("收到", mode, " ", code or "只用静态表")
    if mode in ("L", "Q"):
        chosen = choose(mode, bytes.fromhex(code), len(market), col, eligible, args.seed)
        items = [(i, None, None) for i in chosen]
    else:
        items = from_table(doc, mode, col, eligible, args.seed)
    for i, word, p in items:
        print(
            market[i],
            "" if word is None else f"编号 {word:02d}",
            "" if p is None else f"{p / 100:.2f}%",
        )
    # Answers live in a separate file. The selected names are already fixed.
    if args.settle:
        truth = json.loads((HERE / "answers.json").read_text(encoding="utf-8"))
        print("到期核对")
        for i, _, _ in items:
            print(market[i], "命中" if truth[market[i]][col] else "未命中")


if __name__ == "__main__":
    main()
