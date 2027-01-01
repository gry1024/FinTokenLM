"""Run only before the first planned issue. Smoke mode is offline, never stores a forecast."""

from __future__ import annotations
from core import FIELD, LEDGER, FIRST, PLAN, Predictor, read, digest, encode, utc
from sealed import assemble, put, settings, spec, sealed, inputs
from engine.market import iso
import argparse
import time
from threadpoolctl import threadpool_limits


def initialize(now):
    path = LEDGER / "spec.json"
    if not path.exists():
        current = settings()
        while True:
            try:
                stamp = now()
                break
            except Exception as e:
                if time.time() >= FIRST:
                    raise
                print("waiting for exchange clock", repr(e)[:200], flush=True)
                time.sleep(10)
        if stamp >= FIRST * 1000:
            raise RuntimeError("study must open before first scheduled forecast")
        put(path, dict(**current, opened_ms=stamp))
    return spec()


def issue(model, t, now, s, prev):
    call = LEDGER / "calls" / f"{t}.json"
    pred = LEDGER / "pred" / f"{t}.json"
    if call.exists():
        raise FileExistsError(call)
    if not pred.exists():
        forecast = assemble(model, t, s)
        put(pred, forecast)
    else:
        # A temporary time-service failure after fsync must not change the initial file.
        forecast = read(pred)
        _, _, meta = inputs(t, s)
        if forecast["origin"] != t or any(forecast[k] != v for k, v in meta.items()):
            raise ValueError("cannot resume previous prediction")
    fingerprint = digest(pred)
    stamp = now()
    timely = max(forecast["stamps"].values()) <= stamp < (t + 300) * 1000
    record = dict(
        origin=t,
        after=t + 300,
        end=t + 3900,
        issued_ms=stamp,
        previous=prev,
        prediction=fingerprint,
        valid=timely,
    )
    put(call, record)
    print(
        iso(t),
        "sealed" if timely else "late",
        "elapsed",
        round(stamp / 1000 - t, 1),
        "s",
        flush=True,
    )
    return digest(call)


def stream():
    # This is the only online call. It retrieves Binance server time, never a price.
    from engine.feed import now
    import fcntl

    LEDGER.mkdir(exist_ok=True)
    lock = (LEDGER / "active.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    s = initialize(now)
    previous, done = sealed(s)
    model = Predictor()
    print(
        "study",
        digest(LEDGER / "spec.json"),
        "hourly UTC",
        iso(FIRST),
        "to",
        iso(PLAN[-1]),
        flush=True,
    )
    for t in PLAN:
        if t in done:
            continue
        while True:
            # The local clock controls sleeping only. A receipt requires exchange time.
            delta = t + 3 - time.time()
            if delta > 0:
                time.sleep(min(delta, 120))
                continue
            try:
                if not all((FIELD / k / "calls" / f"{t}.json").exists() for k in ("live", "pair")):
                    if time.time() < t + 299:
                        time.sleep(2)
                        continue
                before = now()
                if before >= (t + 300) * 1000:
                    print(iso(t), "missed", flush=True)
                    break
                if before < t * 1000:
                    time.sleep(2)
                    continue
                previous = issue(model, t, now, s, previous)
                break
            except Exception as e:
                print(iso(t), repr(e)[:240], flush=True)
                with (LEDGER / "incidents.jsonl").open("ab") as log:
                    log.write(
                        encode(
                            dict(origin=t, local_ms=int(time.time() * 1000), detail=repr(e)[:240])
                        )
                        + b"\n"
                    )
                if time.time() >= t + 305:
                    break
                time.sleep(4)
    print("issue period complete. Score separately after settlement.", flush=True)


def smoke():
    import numpy as np
    from engine.codec import AT

    s = settings()
    t = utc("2026-12-31T14:00:00Z")
    model = Predictor()
    send, _, _ = inputs(t, s)
    test = assemble(model, t, s)
    with np.load(FIELD / "data/live/language/pred" / f"{t}.npz") as z:
        if z["assets"].tolist() != s["senders"]:
            raise ValueError("source order")
        q = model.reader.forecast(send)
        gap = np.max(np.abs(q["raw"][:, AT] - z["raw"][:, AT]))
        if gap > 2.0e-6 or not np.array_equal(test["message"]["W"], z["context"][:, -1, 3]):
            raise ArithmeticError(("upstream mismatch", gap))
    print(
        "offline prefix only",
        iso(t),
        "markets",
        len(test["assets"]),
        "models",
        len(test["p"]),
        "max source raw difference",
        float(gap),
        "no record written",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["smoke", "run"])
    args = p.parse_args()
    with threadpool_limits(1):
        (stream if args.action == "run" else smoke)()
