"""Portable reader. Only this file, spec.json and the selected .u16 are needed."""
from pathlib import Path
from functools import lru_cache
import argparse
import hashlib
import json
import struct

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "spec.json").read_text(encoding="utf8"))


@lru_cache(maxsize=2)
def _payload(arm):
    data = (HERE / (arm + ".u16")).read_bytes()
    if len(data) != 32 * 22 * 2:
        raise ValueError("expected a 32 by 22 probability table")
    return data


def table(arm, epoch):
    if arm not in SPEC["arms"] or not isinstance(epoch, int) or epoch % 3600:
        raise ValueError("expected W or C, and the UTC hour boundary in integer seconds")
    return _payload(arm)


def lookup(arm, index, epoch):
    if not 0 <= index < 32:
        raise ValueError("word outside 0..31")
    raw = struct.unpack_from("<22H", table(arm, epoch), 44 * index)
    return {name:q / 10000 for name, q in zip(SPEC["columns"], raw)}


def decode10(arm, payload, epoch):
    if len(payload) != 10:
        raise ValueError("expected ten bytes for the sixteen markets in spec.json")
    stream = int.from_bytes(payload, "big")
    rows = {}
    for i, market in enumerate(SPEC["assets"]):
        code = (stream >> (75 - 5*i)) & 31
        rows[market] = {"id":code, "p":lookup(arm, code, epoch)}
    return rows


def overlay(arm, prior, epoch):
    """Produce a fresh in-memory 32×66 buffer. Do not write it over a signed table."""
    short = table(arm, epoch)
    name = "experiments/meaning/W.u16" if arm == "W" else "experiments/meaning/wire/C.u16"
    if hashlib.sha256(prior).hexdigest() != SPEC["inputs_sha256"][name]:
        raise ValueError("unrecognized prior table version")
    return b"".join(short[44*i:44*(i+1)] + prior[132*i+44:132*(i+1)] for i in range(32))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=SPEC["arms"])
    cli.add_argument("index", type=int)
    cli.add_argument("epoch", type=int)
    args = cli.parse_args()
    print(json.dumps(lookup(args.arm, args.index, args.epoch), indent=2))
