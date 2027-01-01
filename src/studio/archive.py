"""Build a file://-compatible, inspectable view of closed inputs and sealed runs.

The source ledger is never written here. Per-hour assets are independent payloads
so loading a saved forecast does not trigger a network request. Exact tensor
bytes are preserved in base64, with a typed-array shape for the browser.
"""

from __future__ import annotations
import argparse, sys, gzip, json, time, base64, hashlib, os
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import ROOT, blocks, GATE
from engine.codec import GRID, AT
from study.record import Observation, Trial
from engine.prospect import digest

SITE = ROOT / "site" / "data"
ARM = ("word", "base", "raw", "candle", "raw_word", "soft", "shape")
PAIR = ("live", "pair")
FEATURED = 1798720200


def plain(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def text(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=plain, allow_nan=False)


def typed(a):
    a = np.ascontiguousarray(a)
    kind = str(a.dtype)
    return dict(dtype=kind, shape=a.shape, bytes=base64.b64encode(a.tobytes()).decode())


def emit(name, data, compress=True):
    source = text(data)
    if compress:
        source = (
            '"'
            + base64.b64encode(gzip.compress(source.encode(), compresslevel=5, mtime=0)).decode()
            + '"'
        )
    # Permit the script to load directly on a local drive. It contains no
    # JS expressions except for this assignment to a fixed name.
    content = "globalThis.QData[" + text(name) + "]=" + source + ";\n"
    file = SITE / (name + ".js")
    file.parent.mkdir(parents=True, exist_ok=True)
    temp = file.with_suffix(".tmp")
    temp.write_text(content, encoding="utf-8")
    os.replace(temp, file)
    return len(content)


def rounded(d, decimals=6):
    return np.round(np.asarray(d, dtype=float), decimals).tolist()


def real(source, t):
    data = source.realized(t)
    return dict(
        rv=rounded(data["rv"]),
        net=rounded(data["net"]),
        count=data["count"].astype("i8"),
        ratio=rounded(data["ratio"]),
        previous=rounded(data["previous"]),
        asof=source.actual[t]["asof_ms"],
        at_start=data["at_start"],
        at_end=data["at_end"],
        packet=source.actual[t]["receipt"],
    )


def history(source):
    rows = []
    for lo, hi, g in source.spans:
        b, t = blocks(g[0])
        values = [b]
        for a in g[1:]:
            raw, times = blocks(a)
            if not np.array_equal(times, t):
                raise ValueError("clock")
            values.append(raw)
        rows.append(
            dict(
                start=lo,
                end=hi,
                values=typed(np.stack(values).astype("<f8")),
                close=typed(g[:, 19::20, 4].astype("<f8")),
            )
        )
    return rows


def outcome(source, t):
    truth = source.realized(t)
    return dict(
        seq=typed(source.sequence(t).astype("u1")),
        returns=typed(truth["returns"]),
        rv=typed(truth["vol"]),
        count=typed(truth["trades"].astype("i4")),
    )


def block(run):
    keys = (
        "context",
        "state",
        "price",
        "branches",
        "values",
        "word_next_i",
        "base_next_i",
        "word_ar_prob",
        "word_ar_up",
        "word_ar_price_q",
        "word_ar_vol_q",
        "word_ar_totals",
        "word_ar_words",
        "word_ar_samples",
        "base_ar_prob",
        "base_ar_up",
        "base_ar_samples",
        "base_ar_price_q",
        "base_ar_vol_q",
        "base_ar_totals",
    )
    return {k: typed(run[k]) for k in (*keys, *ARM) if k in run}


def small(run, receipt):
    p = {k: rounded(run[k][:, AT]) for k in ARM if k in run}
    return dict(
        ms=receipt["issued_ms"],
        hash=receipt["pred"],
        parent=receipt["parent"],
        prev=receipt["previous"],
        p=p,
        ar=rounded(run["word_ar_prob"]),
        up=rounded(run["word_ar_up"]),
        control=rounded(run["base_ar_prob"]),
        last=run["last"],
        tail=run["context"][:, -1, 3],
    )


def archive(source, until, write_frames=True, incremental=True):
    trial = Trial(source, "language", until)
    info = trial.summary()
    info["frames"] = {}
    actual = {}
    info["answer"] = actual
    info.update(assets=source.names, units=source.scales, gate=GATE, grid=GRID, featured=FEATURED)
    partition = defaultdict(list)
    for t in trial.valid:
        partition[t // 3600].append(t)
    sizes = []
    for h, origins in partition.items():
        records = {}
        name = "session/" + str(h)
        key = hashlib.sha256(
            text([(t, trial.issued[t]["pred"], t in trial.ready) for t in origins]).encode()
        ).hexdigest()
        hit = SITE / (name + ".js")
        recent = hit.exists() and incremental
        if recent:
            with hit.open(encoding="utf-8") as f:
                recent = key in f.readline(130)
        save = write_frames and not recent
        for t in origins:
            receipt = trial.issued[t]
            run = trial.data(
                t,
                None
                if save
                else ["word_ar_prob", "word_ar_up", "base_ar_prob", "last", "context", *ARM],
            )
            info["frames"][t] = small(run, receipt)
            if save:
                records[t] = dict(pred=block(run))
            if t in trial.ready:
                actual[t] = real(source, t)
                if save:
                    records[t]["actual"] = outcome(source, t)
        if save:
            packed = base64.b64encode(gzip.compress(text(records).encode(), 5, mtime=0)).decode()
            s = "// " + key + "\nglobalThis.QData[" + text(name) + ']="' + packed + '";\n'
            hit.parent.mkdir(exist_ok=True, parents=True)
            tmp = hit.with_suffix(".partial")
            tmp.write_text(s)
            os.replace(tmp, hit)
        if write_frames:
            sizes.append(hit.stat().st_size)
    if write_frames:
        print("paths", len(info["frames"]), sum(sizes), flush=True)
        print("tapes", emit("tapes", history(source)), flush=True)
        print("catalog", emit("catalog", info, False), flush=True)
    return info


def desk_case(z, record):
    probs = {k[3:]: rounded(v) for k, v in z.items() if k.startswith("p__")}
    codes = {k[6:]: v for k, v in z.items() if k.startswith("code__")}
    return dict(
        ms=record["issued_ms"],
        hash=record["pred"],
        side=z["side"],
        packet=z["packet"].tobytes().hex(),
        prob=probs,
        code=codes,
        brief={k: rounded(v) for k, v in z.items() if k.startswith(("brief__", "lang__"))},
        h=z["sequence__h"],
    )


def desk(source, until):
    trial = Trial(source, "desk", until)
    records = {t: desk_case(trial.data(t), trial.issued[t]) for t in trial.valid}
    answer = {t: real(source, t) for t in trial.ready}
    return dict(
        **trial.summary(),
        frames=records,
        assets=source.names,
        units=source.scales,
        gates=source.gates,
        answer=answer,
    )


def desk_tables():
    with np.load(ROOT / "src/models/dispatch.npz") as z:
        return {
            k: rounded(z[k], 10)
            for k in ("R", "N", "centers3", "table__project_parity_logistic", "table__none")
        }


def book():
    get = lambda path: json.loads((ROOT / path).read_text())
    d = get("experiments/glossary/words.json")
    print("units", emit("units", get("src/models/units.json"),False))
    # The seven strokes in a tile are ranks of probabilities in the frozen
    # training codebook. They never depend on the path currently being scored.
    with np.load(ROOT / "src/language/weights/lexicon.npz") as z:
        keys = [4, 11, 14, 17, 21, 48, 55]
        values = z["profile"]
        rank = values[:, keys].argsort(axis=0).argsort(axis=0)
        vec = z["book"]
        near = ((vec[:, None, :] - vec[None, :, :]) ** 2).sum(2).argsort(axis=1)
        d.update(labels66=z["fields"].tolist(), strokes=keys)
        for j, word in enumerate(d["words"]):
            assert j == word["id"]
            word.update(profile=rounded(values[j]), glyph=rank[j], near=near[j, 1:5])
    print("words", emit("vocab", d, False))
    print(
        "examples",
        emit(
            "examples",
            dict(matches=get("experiments/glossary/evidence.json"), anchors=get("experiments/glossary/landmarks.json")),
        ),
    )
    print(
        "cases",
        emit(
            "cases",
            dict(
                portfolio=get("experiments/portfolio/results/cases.json"),
                cross=get("experiments/portfolio/cross/evidence.json"),
                alarms=get("experiments/alarm/results/cases.json"),
            ),
        ),
    )


def build(only, until, fresh=False):
    SITE.mkdir(parents=True, exist_ok=True)
    if "book" in only:
        book()
    if "paths" in only or "desk" in only:
        a = Observation(ROOT / "data/live")
        if "paths" in only:
            archive(a, until, incremental=not fresh)
        if "desk" in only:
            b = Observation(ROOT / "data/pair")
            data = dict(live=desk(a, until), pair=desk(b, until), table=desk_tables())
            print("desk", emit("desk", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--only", choices=["book", "paths", "desk"], nargs="+", default=["book", "paths", "desk"]
    )
    p.add_argument("--until", type=int, default=int(time.time()))
    p.add_argument("--fresh", action="store_true")
    args = p.parse_args()
    build(args.only, args.until, args.fresh)
