"""Compact labels for two candidate-list baselines, no third-party dependencies.

All channels know the same live roster order. Bit lengths exclude this common context.
"""

from __future__ import annotations

from itertools import combinations
from math import comb, perm
from random import Random


def capacity(n):
    """Maximal equal-length fallback lists. One rank covers all three lists."""
    budget = 5 * n
    k = max(i for i in range(1, n + 1) if (perm(n, i) ** 3 - 1).bit_length() <= budget)
    lbits = (perm(n, k) ** 3 - 1).bit_length()
    qbits = (comb(n, 2) ** 9 - 1).bit_length()
    return k, lbits, qbits


def rank_list(values, n):
    order = list(range(n))
    code = 0
    for symbol in values:
        i = order.index(symbol)
        code = code * len(order) + i
        order.pop(i)
    return code


def unpack_list(number, n, k):
    indices = []
    for j in range(k - 1, -1, -1):
        number, rem = divmod(number, n - j)
        indices.append(rem)
    if number != 0:
        raise ValueError("unknown permutation")
    order = list(range(n))
    return [order.pop(i) for i in reversed(indices)]


def wire_type(option, n):
    k, lbits, qbits = capacity(n)
    if option == "L" or qbits > 5 * n:
        return "L", k, lbits
    return "Q", 2, qbits


def pack(option, scores, n, seed):
    """Encode 3 ordered fallback lists or 9 unordered pairs, breaking ties before sending."""
    mode, k, bits = wire_type(option, n)
    rng = Random(seed)
    pairs = list(combinations(range(n), 2))
    out = 0
    for i in range(9, 12) if mode == "L" else range(9):
        order = list(range(n))
        rng.shuffle(order)
        order.sort(key=lambda a: scores[a][i], reverse=True)
        if mode == "L":
            out = out * perm(n, k) + rank_list(order[:k], n)
        else:
            out = out * len(pairs) + pairs.index(tuple(sorted(order[:2])))
    return out.to_bytes((bits + 7) // 8, "big")


def decode(option, packet, n):
    mode, k, bits = wire_type(option, n)
    if len(packet) != (bits + 7) // 8:
        raise ValueError("wrong packet length")
    value = int.from_bytes(packet, "big")
    pairs = list(combinations(range(n), 2))
    lists = []
    for _ in range(3 if mode == "L" else 9):
        value, code = divmod(value, perm(n, k) if mode == "L" else len(pairs))
        lists.append(unpack_list(code, n, k) if mode == "L" else list(pairs[code]))
    if value:
        raise ValueError("invalid list code")
    return lists[::-1]


def choose(option, packet, n, col, allowed, seed):
    mode, _, _ = wire_type(option, n)
    order = decode(option, packet, n)[col // 3 if mode == "L" else col]
    selected = [a for a in order if a in allowed][:2]
    return selected + Random(seed).sample(sorted(set(allowed) - set(selected)), 2 - len(selected))


def rank_weights(n, allowed, k):
    """Inclusion probabilities for uniformly sampled clients of a given size, no ties.

    A market of rank r (zero based) must be eligible, with 0 or 1 better eligible.
    Beyond k transmitted names, the leftover review slots are split symmetrically.
    """
    weight = []
    for r in range(k):
        pool = n - r - 1
        count = comb(pool, allowed - 1) + r * comb(pool, allowed - 2)
        weight.append(count / comb(n, allowed))
    if k < n:
        weight.extend([max(0.0, 2 - sum(weight)) / (n - k)] * (n - k))
    return weight
