"""Read the exact dual prefix and validate the local receipt chain. No order or market API."""

from __future__ import annotations

from core import (
    HERE,
    FIELD,
    BASE,
    FIRST,
    LAST,
    PLAN,
    MODELS,
    PAIRS,
    WEIGHTS,
    LEDGER,
    read,
    encode,
    digest,
)
from hashlib import sha256
from io import BytesIO
import os
import numpy as np


def put(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    part = path.with_suffix(".partial")
    with part.open("wb") as f:
        f.write(encode(doc))
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def manifest():
    own = ("core.py", "sealed.py", "launch.py", "fit.py", "judge.py", "weights.npz", "预设.md")
    other = [
        "src/models/units.json",
        "data/live/spec.json",
        "data/pair/spec.json",
        "src/language/weights/lexicon.npz",
        "experiments/dispatch/coding.py",
        "src/study/record.py",
    ]
    other.extend(f"src/language/weights/raw-{s}.pt" for s in (47, 131, 509))
    other.extend("src/engine/" + s + ".py" for s in ("market", "codec", "feed", "law"))
    other.extend(
        "src/language/" + s + ".py"
        for s in ("lexicon", "reader", "tape", "model", "dataset", "generate", "fit", "stream")
    )
    return {**{"own/" + s: digest(HERE / s) for s in own}, **{s: digest(FIELD / s) for s in other}}


def settings():
    live, pair = [read(FIELD / z / "spec.json") for z in ("live", "pair")]
    if live["assets"] != BASE or pair["senders"] != BASE or set(BASE) & set(pair["assets"]):
        raise ValueError("unexpected instruments")
    if pair["root"] != digest(FIELD / "data/live/spec.json") or not all(
        q["first"] <= FIRST <= LAST <= q["last"] for q in (live, pair)
    ):
        raise ValueError("source plan mismatch")
    with np.load(WEIGHTS) as z:
        if str(z["lexicon_sha"]) != digest(FIELD / "src/language/weights/lexicon.npz") or str(
            z["units_sha"]
        ) != digest(FIELD / "src/models/units.json"):
            raise ValueError("wrong fitted vocabulary or scale")
    return dict(
        first=FIRST,
        last=LAST,
        step=3600,
        lag=300,
        horizon=3600,
        assets=pair["assets"],
        senders=BASE,
        arms=list(MODELS),
        primary=[list(p) for p in PAIRS],
        files=manifest(),
    )


def spec():
    saved = read(LEDGER / "spec.json")
    created = saved.pop("opened_ms")
    if saved != settings() or created >= FIRST * 1000:
        raise ValueError("different specification or late start")
    return saved


def parents(t):
    refs = {}
    stamps = {}
    for k in ("live", "pair"):
        path = FIELD / k / "calls" / f"{t}.json"
        c = read(path)
        if (
            c["origin"] != t
            or not c["valid"]
            or not t * 1000 <= c["issued_ms"] < (t + 300) * 1000
            or c["after"] != t + 300
            or c["end"] != t + 3900
            or c["data"] != digest(FIELD / k / "data" / f"{t}.npz")
        ):
            raise ValueError("ineligible source receipt " + k)
        if k == "pair" and (c["source"] != refs["live"] or c["issued_ms"] < stamps["live"]):
            raise ValueError("pair is not bound to live")
        refs[k] = digest(path)
        stamps[k] = c["issued_ms"]
    return refs, stamps


def tape(k, t, assets):
    """Never open a packet with stamp > t. No actuals or stored original predictions."""
    folder = FIELD / k / "data"
    available = sorted(
        (int(f.stem) for f in folder.glob("*.npz") if f.stem.isdecimal() and int(f.stem) <= t),
        reverse=True,
    )
    begin = t - 25 * 3600
    cutoff = t
    frames = []
    signatures = []
    for stamp in available:
        if stamp != cutoff:
            raise ValueError("non-contiguous " + k)
        block = (folder / f"{stamp}.npz").read_bytes()
        with np.load(BytesIO(block), allow_pickle=False) as z:
            if z["assets"].tolist() != assets:
                raise ValueError("mixed symbols")
            g = z["g"]
        if g.shape[:1] != (16,) or g.shape[2] != 8 or not np.isfinite(g).all():
            raise ValueError("bad cells")
        start = stamp - 15 * g.shape[1]
        if not np.all(g[:, :, 0] == np.arange(start // 15, stamp // 15)[None, :]):
            raise ValueError("invalid close clock")
        frames.append(g[:, max(0, (begin - start) // 15) :])
        signatures.append((stamp, sha256(block).hexdigest()))
        cutoff = start
        if cutoff <= begin:
            break
    if cutoff > begin:
        raise ValueError("insufficient warm-up")
    return dict(zip(assets, np.concatenate(frames[::-1], axis=1))), sha256(
        encode(signatures)
    ).hexdigest()


def inputs(t, s):
    refs, stamps = parents(t)
    send, d1 = tape("live", t, s["senders"])
    receive, d2 = tape("pair", t, s["assets"])
    meta = dict(parents=refs, stamps=stamps, tapes=dict(live=d1, pair=d2))
    return send, receive, meta


def assemble(model, t, s):
    send, receive, meta = inputs(t, s)
    pred = model.issue(t, send, receive)
    return dict(**pred, **meta)


def sealed(s, replay=None):
    previous = digest(LEDGER / "spec.json")
    issued = {}
    for p in sorted((LEDGER / "calls").glob("*.json")):
        t = int(p.stem)
        c = read(p)
        pred = LEDGER / "pred" / f"{t}.json"
        if (
            t not in PLAN
            or t != c["origin"]
            or c["after"] != t + 300
            or c["end"] != t + 3900
            or c["previous"] != previous
            or digest(pred) != c["prediction"]
        ):
            raise ValueError("receipt or prediction chain mismatch")
        r = read(pred)
        if r["assets"] != s["assets"] or r["senders"] != s["senders"] or r["origin"] != t:
            raise ValueError("forecast metadata")
        send, receive, meta = inputs(t, s)
        if any(r[k] != v for k, v in meta.items()) or not set(r["p"]) == set(MODELS):
            raise ValueError("forecast inputs")
        if replay is not None:
            check = replay.issue(t, send, receive)
            for name in MODELS:
                np.testing.assert_allclose(r["p"][name], check["p"][name], rtol=0, atol=2.0e-6)
            for name in r["message"]:
                np.testing.assert_allclose(
                    r["message"][name], check["message"][name], rtol=0, atol=1.0e-10
                )
        valid = max(meta["stamps"].values()) <= c["issued_ms"] < (t + 300) * 1000
        if c["valid"] != valid:
            raise ValueError("receipt was out of time")
        previous = digest(p)
        issued[t] = (c, r)
    return previous, issued
