"""Exact 29-name packets. The roster and July table version are shared."""

from __future__ import annotations
from itertools import combinations
from math import comb, perm, prod
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[4]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from meaning.attention.decision.wire import rank_list, unpack_list

N = 29
LISTS = {"Pair": (2,) * 9, "L": (10,) * 3, "Rank": (3, 4, 3) * 3, "RVonly": (10,) * 3}


def bases(mode):
    return [comb(N, 2) if mode == "Pair" else perm(N, k) for k in LISTS[mode]]


def bits(mode):
    return (prod(bases(mode)) - 1).bit_length()


def pack(mode, scores, seed=302):
    """scores[market][question]. L expects the three pooled scores."""
    number = 0
    rng = Random(seed)
    for j, (k, base) in enumerate(zip(LISTS[mode], bases(mode))):
        order = list(range(N))
        rng.shuffle(order)
        order.sort(key=lambda i: -scores[i][j])
        group = order[:k]
        digit = (
            list(combinations(range(N), 2)).index(tuple(sorted(group)))
            if mode == "Pair"
            else rank_list(group, N)
        )
        number = number * base + digit
    return number.to_bytes((bits(mode) + 7) // 8, "big").hex()


def decode(mode, packet):
    b = bytes.fromhex(packet)
    if len(b) != (bits(mode) + 7) // 8:
        raise ValueError("Packet length mismatch")
    x = int.from_bytes(b, "big")
    groups = []
    for k, base in reversed(list(zip(LISTS[mode], bases(mode)))):
        x, u = divmod(x, base)
        group = list(combinations(range(N), 2))[u] if mode == "Pair" else unpack_list(u, N, k)
        groups.append(list(group))
    if x:
        raise ValueError("Out-of-range packet")
    return groups[::-1]


def pack_ids(codes):
    assert len(codes) == N
    bits = 0
    for word in codes:
        bits = (bits << 5) | int(word)
    return bits.to_bytes(19, "big").hex()


def unpack_ids(packet):
    x = int(packet, 16)
    return [(x >> (5 * (N - i - 1))) & 31 for i in range(N)]


def choose(order, allowed, seed=302):
    fixed = [a for a in order if a in allowed][:2]
    return fixed + Random(seed).sample(sorted(set(allowed) - set(fixed)), 2 - len(fixed))


def pick(table, packet, task, allowed, seed=302):
    ids = unpack_ids(packet)
    names = list(allowed)
    Random(seed).shuffle(names)
    names.sort(key=lambda i: -int(table[i][ids[i]][task]))
    return names[:2]
