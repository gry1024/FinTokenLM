"""A single trading day in 288 causal tuples. No account, network or future data.

    python tape.py example ATOM 1798720200 --out my.qlm
    python tape.py encode samples/ATOM.csv --asset ATOM --out from-csv.qlm
    python tape.py inspect my.qlm --csv tokens.csv
    python tape.py predict my.qlm --out forecast.json

Pack, unpack and inspect only require the Python standard library.
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent
for _d in ("src", "data", "experiments"):
    _p = str(_ROOT / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import csv
import hashlib
import json
import math
import re
import struct
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEXICON = ROOT / "src/language" / "weights" / "lexicon.npz"
N = 288
BITS = (6, 4, 4, 5)
COUNTS = (48, 16, 14, 32)
HEADER = struct.Struct("<4sI20s3d8s")
FIELDS = ("start_unix", "open", "high", "low", "close", "trades", "quote_usdt", "net_buy_usdt")
FEATURE = 1798720200


def book_id(path=LEXICON):
    return hashlib.sha256(path.read_bytes()).digest()[:8]


def check(t, symbol, units):
    if t % 300 or not 0 < t < 2**32:
        raise ValueError("行情截止时间须为 UTC 五分钟边界的 Unix 秒")
    if not re.fullmatch("[A-Z0-9]{1,20}", symbol):
        raise ValueError("资产代码限 1–20 位大写字母与数字，不含交易币种后缀")
    if len(units) != 3 or not all(math.isfinite(v) and v > 0 for v in units):
        raise ValueError("必须给出正的历史波动、成交额和成交笔数单位")


def pack(t, symbol, units, tokens, *, keep_word=True, lexicon=LEXICON):
    check(t, symbol, units)
    if len(tokens) != N:
        raise ValueError("需要连续 288 组 I、P、D、W")
    magic = b"QLM1" if keep_word else b"QLI1"
    prefix = HEADER.pack(magic, t, symbol.encode("ascii"), *units, book_id(lexicon))
    payload = bytearray()
    widths = BITS if keep_word else BITS[:-1]
    word, n = 0, 0
    for row in tokens:
        if len(row) < len(widths):
            raise ValueError("分量不足")
        for v, width, cap in zip(row, widths, COUNTS):
            if not 0 <= v < cap or int(v) != v:
                raise ValueError(f"分量取值不在 [0, {cap})")
            word = word << width | int(v)
            n += width
            if n >= 8:
                n -= 8
                payload.append(word >> n)
                word &= (1 << n) - 1
    assert not n
    tail = struct.pack("<I", zlib.crc32(prefix + payload))
    return prefix + tail + payload


def unpack(packet, lexicon=LEXICON):
    if len(packet) < 64:
        raise ValueError("文件不足 64 字节")
    magic, t, name, a, b, c, tag = HEADER.unpack(packet[:60])
    if magic not in (b"QLM1", b"QLI1"):
        raise ValueError("需要 QLM1 或 QLI1 文件")
    widths = BITS if magic == b"QLM1" else BITS[:-1]
    if len(packet) != 64 + N * sum(widths) // 8:
        raise ValueError("文件长度和分量数不匹配")
    if zlib.crc32(packet[:60] + packet[64:]) != struct.unpack("<I", packet[60:64])[0]:
        raise ValueError("文件的内容校验未通过")
    if lexicon is not None and tag != book_id(lexicon):
        raise ValueError("词典版本与文件不符")
    symbol = name.rstrip(b"\x00").decode("ascii")
    check(t, symbol, (a, b, c))
    tokens, word, n = [], 0, 0
    data = iter(packet[64:])
    for _ in range(N):
        row = []
        for width, cap in zip(widths, COUNTS):
            if n < width:
                word = word << 8 | next(data)
                n += 8
            n -= width
            j = word >> n
            if j >= cap:
                raise ValueError("词号超出范围")
            word &= (1 << n) - 1
            row.append(j)
        tokens.append(row)
    return dict(format=magic.decode(), asset=symbol, t=t, u=[a, b, c], book=tag.hex(), tokens=tokens)


def encode_15s(rows, symbol, units, keep_word=True):
    """One extra hour initializes the oldest causal features, never the targets."""
    import numpy as np
    from engine.market import blocks
    from language.tape import prepare
    from language.lexicon import Lexicon

    g = np.asarray(rows, dtype=float)
    if g.ndim != 2 or g.shape[1] != 8 or len(g) < 6000:
        raise ValueError("需要至少 6000 个闭合的 15 秒行情格，8 列")
    g = g[-6000:].copy()
    if (
        not np.isfinite(g).all()
        or (g[:, 0] % 15 != 0).any()
        or (g[:, 1:5] <= 0).any()
        or (g[:, 5:7] < 0).any()
        or (g[:, 5] % 1 != 0).any()
        or (np.abs(g[:, 7]) > g[:, 6] + 1e-6).any()
    ):
        raise ValueError("请检查时间单位、价格、成交额和净买额")
    g[:, 0] /= 15
    b, times = blocks(g)
    x, k, _, physical = prepare(b, times, np.asarray(units))
    word = Lexicon().encode(x[-N:], k[-N:])[3]
    ids = np.column_stack((physical[-N:], word))
    return pack(int(times[-1]), symbol, units, ids, keep_word=keep_word)


def from_csv(source, symbol, units=None, keep_word=True):
    from collections import deque

    if units is None:
        units = json.loads((ROOT / "src/models" / "units.json").read_text())[symbol]
    with Path(source).open(encoding="utf-8-sig", newline="") as f:
        inp = csv.reader(f)
        if tuple(next(inp)) != FIELDS:
            raise ValueError("CSV 表头须为 " + ",".join(FIELDS))
        g = deque(([float(v) for v in row] for row in inp if row), maxlen=6000)
    return encode_15s(list(g), symbol, units, keep_word)


def example(asset="ATOM", t=FEATURE, csv_out=None, keep_word=True):
    from study.record import Observation

    # The raw packets contain only observations. Never read the actual outcome.
    src = Observation(ROOT / "data/live")
    i = src.names.index(asset)
    data = src.cells(t - 90000, t)[i].copy()
    data[:, 0] *= 15
    if csv_out:
        with Path(csv_out).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(FIELDS)
            for r in data.tolist():
                r[0], r[5] = int(r[0]), int(r[5])
                writer.writerow(r)
    return encode_15s(data, asset, src.scales[i], keep_word)


def predict(packet, draws=128, include_sequences=False, original_batch=False):
    """Consume symbols only. Neither past closing prices nor realized returns are read."""
    import numpy as np
    import torch
    from engine.market import GATE, BASE
    from engine.codec import predicted_cdf, GRID, AT
    from language.lexicon import Lexicon
    from language.tape import clock, anchor
    from language.fit import SEEDS, read, ckpt
    from language.model import mix
    from language.generate import Generator, aggregate, STEPS

    info = unpack(packet)
    word = info["format"] == "QLM1"
    t = info["t"]
    lex = Lexicon()
    ids = np.asarray(info["tokens"], dtype=np.int64)
    if not word:
        ids = np.column_stack([ids, np.zeros(N, dtype=np.int64)])
    cal = clock(t + np.arange(1 - N, 1) * 300)
    data = dict(ids=torch.as_tensor(ids[None]), cal=torch.as_tensor(cal[None]))
    future = torch.tensor(clock(t + np.arange(1, STEPS + 1)[None] * 300))
    scale = torch.tensor(anchor(lex.amp[ids[:, 0]])[-1:])
    # The signed run drew its random numbers for 16 assets at once. The same
    # stream can be reproduced by reserving its original row in a batch of
    # copies. Attention never mixes batch rows. No other asset is needed.
    names = sorted(BASE) if original_batch else [info["asset"]]
    slot = names.index(info["asset"])
    generation = {k: x.expand(len(names), -1, -1) for k, x in data.items()}
    future = future.expand(len(names), -1, -1)
    arms = {}
    with torch.inference_mode():
        for key in ["word", "base"] if word else ["base"]:
            parameters, next_prob, paths, codes, steps = [], [], [], [], []
            for seed in SEEDS:
                model = read(ckpt(key, "fit", seed), "cpu")
                h, _ = model.encoder(data)
                parameters.append(mix(model.hour(h[:, -1]), scale, True).numpy())
                next_prob.append(model.amplitude(h[:, -1], scale).numpy())
                if draws:
                    row, val = Generator(model, lex, seed + t).sample(generation, future, draws)
                    paths.append(aggregate(val)[slot].numpy())
                    if include_sequences:
                        codes.append(row[slot].numpy())
                        steps.append(val[slot].numpy())
            law = predicted_cdf(np.stack(parameters))[0]
            item = arms[key] = dict(
                p=float(law[AT]), survival=law.tolist(), next_I=np.mean(next_prob, axis=0)[0].tolist()
            )
            if paths:
                a = np.concatenate(paths)
                item.update(
                    n=len(a),
                    p_generated=float(np.mean(a[:, 0] > GATE)),
                    p_up=float(np.mean(a[:, 1] > 1e-5)),
                    rv_bp_q=np.quantile(a[:, 0] * info["u"][0], [0.05, 0.5, 0.95]).tolist(),
                    return_bp_q=np.quantile(a[:, 1] * info["u"][0], [0.05, 0.5, 0.95]).tolist(),
                )
                if include_sequences:
                    item["symbols"] = np.concatenate(codes).tolist()
                    item["v_return_rate"] = np.concatenate(steps).tolist()
    return dict(
        asset=info["asset"],
        origin=t,
        gate_bp=GATE * info["u"][0],
        units=info["u"],
        batch_size=len(names),
        slot=slot,
        support_multiple=GRID.tolist(),
        arms=arms,
    )


def main():
    p = argparse.ArgumentParser(description="输入成交摘要，输出可单独续写的行为文件")
    cmds = p.add_subparsers(dest="cmd", required=True)
    e = cmds.add_parser("example", help="从随附的原始行情提取一天")
    e.add_argument("symbol", nargs="?", default="ATOM")
    e.add_argument("origin", nargs="?", type=int, default=FEATURE)
    e.add_argument("--source-csv", type=Path)
    c = cmds.add_parser("encode", help="按样例列定义转换连续 25 小时的 15 秒摘要")
    c.add_argument("source", type=Path)
    c.add_argument("--asset", required=True)
    c.add_argument("--units", nargs=3, type=float, metavar=("RV", "USDT", "COUNT"))
    for sub in [c, e]:
        sub.add_argument("--out", required=True, type=Path)
        sub.add_argument("--ipd", action="store_true")
    d = cmds.add_parser("inspect", help="无需机器学习依赖即可查看序列")
    d.add_argument("packet", type=Path)
    d.add_argument("--csv", type=Path)
    m = cmds.add_parser("predict", help="仅由符号和时钟推理")
    m.add_argument("packet", type=Path)
    m.add_argument("--draws", type=int, default=128, choices=range(0, 1025), metavar="0..1024")
    m.add_argument("--out", type=Path)
    m.add_argument("--original-batch", action="store_true", help="按首批 16 个市场的随机数位置还原续写")
    m.add_argument("--full", action="store_true", help="同时导出逐步情景")
    args = p.parse_args()
    if args.cmd in ["encode", "example"]:
        if args.cmd == "encode":
            packet = from_csv(args.source, args.asset, args.units, not args.ipd)
        else:
            packet = example(args.symbol, args.origin, args.source_csv, not args.ipd)
        args.out.write_bytes(packet)
        print(args.out, len(packet), "bytes")
    elif args.cmd == "inspect":
        data = unpack(args.packet.read_bytes(), None)
        rows = data.pop("tokens")
        print(json.dumps({**data, "rows": len(rows), "last": rows[-1]}, ensure_ascii=False, indent=2))
        if args.csv:
            with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
                out = csv.writer(f, lineterminator="\n")
                out.writerow(["end_utc", *list("IPDW"[: len(rows[0])])])
                for i, row in enumerate(rows):
                    stamp = datetime.fromtimestamp(data["t"] + (i + 1 - N) * 300, timezone.utc)
                    out.writerow([stamp.isoformat(), *row])
    else:
        import torch

        torch.set_num_threads(2)
        result = predict(args.packet.read_bytes(), args.draws, args.full, args.original_batch)
        if args.out:
            args.out.write_text(
                json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
            )
            print(args.out)
        print(result["asset"], result["origin"], "gate", round(result["gate_bp"], 4), "bp")
        for k, r in result["arms"].items():
            print(k, "p =", round(r["p"], 7), "p(rollout) =", r.get("p_generated", "off"))


if __name__ == "__main__":
    main()
