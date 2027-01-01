"""Route two replays from the original fixed-release ten bytes. Standard library only."""

from __future__ import annotations

import argparse
import random
import secrets
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Fixed December release and its asset order. These IDs are not the monthly retrains.
MARKETS = "INJ IOST IOTA JASMY LDO LPT MAGIC MANA OP PORTAL ROSE RSR SKL SNX THETA XTZ".split()
COLUMNS = {"RV": 48, "N": 55, "J": 64}
TITLES = {"RV": "相对波动超过 1.3 倍", "N": "相对笔数超过 1.75 倍", "J": "单跳集中度超过 0.5"}


def choose(payload, task, seed, eligible=None):
    """Return the draw, and the tie group to be sampled without replacement."""
    if len(payload) != 10:
        raise ValueError("固定版要求 16 个市场，每家五位")
    bits = int.from_bytes(payload, "big")
    table = (HERE.parent / "W.u16").read_bytes()
    fields = COLUMNS[task]
    keep = set(MARKETS if eligible is None else eligible)
    if len(keep) < 2 or not keep.issubset(MARKETS):
        raise ValueError("候选必须包含名单上至少两个不同市场")
    rows = []
    for j, symbol in enumerate(MARKETS):
        if symbol in keep:
            word = (bits >> (75 - 5 * j)) & 31
            p = struct.unpack_from("<H", table, 2 * (word * 66 + fields))[0]
            rows.append((symbol, word, p))
    cutoff = sorted((r[2] for r in rows), reverse=True)[1]
    winners = [r for r in rows if r[2] > cutoff]
    tied = [r for r in rows if r[2] == cutoff]
    slots = 2 - len(winners)
    return winners + random.Random(seed).sample(tied, slots), tied, slots


def main():
    parser = argparse.ArgumentParser(description="读固定版 W 报文，分配两个回放名额")
    parser.add_argument("task", choices=tuple(COLUMNS))
    parser.add_argument("packet", type=Path, nargs="?", default=HERE / "example.w16")
    parser.add_argument("--seed", type=int, help="在并列时复现抽签")
    parser.add_argument("--eligible", nargs="+", choices=MARKETS)
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    picks, ties, slots = choose(args.packet.read_bytes(), args.task, seed, args.eligible)
    if args.packet == HERE / "example.w16":
        print("历史例子  2026-12-02 01:00 UTC")
    print(TITLES[args.task], "  留五分钟，核对随后一小时")
    if len(ties) > slots:
        print("并列组", " ".join(x[0] for x in ties), "抽取", slots, "个，种子", seed)
    for symbol, word, p in sorted(picks, key=lambda item: -item[2]):
        print(f"{symbol:10} W{word:02d}   {p / 100:.2f}%")


if __name__ == "__main__":
    main()
