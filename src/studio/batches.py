"""One-button live, finite 16-market snapshots. This path never modifies the research archive."""

from __future__ import annotations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Thread, Event, Lock
import time
from hashlib import sha256
import numpy as np

from engine.feed import now, fetch
from engine.market import save, iso
from engine.prospect import read, announce, digest
from language.lexicon import Lexicon
from meaning.wire.send import NEW, encode, pack, unpack
from studio.scale import scales
from meaning.wire.read import TABLE, WEIGHTS, realized, summary


def get_cells(start, stop):
    with ThreadPoolExecutor(4) as pool:
        batch = list(pool.map(lambda symbol: fetch(symbol, start, stop)[0], NEW))
    rows = np.stack(batch)
    if not (rows[:, :, 0] * 15 == np.arange(start, stop, 15)).all():
        raise ValueError("incomplete market observations")
    return rows


def estimate(codes):
    # Predict exactly the probabilities that the 10-byte receiver can read.
    return {k: TABLE[k][np.asarray(codes[k])].astype("d") / 10000 for k in codes} | {
        "mean": np.tile(TABLE["mean"], (len(NEW), 1)).astype("d") / 10000
    }


def result(g, codes):
    raw, y = realized(g)
    out = estimate(codes)
    return dict(
        scale=scales(g),
        raw=raw.tolist(),
        yes=y.tolist(),
        scores={k: (((p - y) ** 2) @ WEIGHTS).tolist() for k, p in out.items()},
    )


class Batches:
    def __init__(self, root):
        self.path = Path(root) / "batches"
        self.path.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.stop = Event()
        self.busy = False
        self.message = ""
        self.target = None
        self.notice = ""
        self.success = 0
        self.book = sha256(TABLE["W"].tobytes()).hexdigest()
        self.background = Thread(target=self.monitor, daemon=True)

    def rows(self):
        for file in sorted(self.path.glob("*/issued.json"), reverse=True):
            row = read(file)
            if row["book"] != self.book or not row["valid"]:
                continue
            where = file.with_name("outcome.json")
            if where.exists():
                row.update(read(where))
                row["status"] = "settled"
            yield row

    def issue(self, t):
        place = self.path / str(t)
        if (place / "issued.json").exists():
            self.message = "这轮已经处理，可在下一个整五分钟收盘后再发。"
            return
        self.message = "同步 16 个交易对过去 65 分钟的成交，并对齐分钟档。"
        past = get_cells(t - 3900, t)
        self.message = "已取得闭合行情，正在编码。"
        codes = encode(past, Lexicon())
        data = {k: unpack(pack(c)).tolist() for k, c in codes.items()}
        payload = pack(codes["W"])
        # Write the inputs and the four arms before asking for the final time.
        if time.time() >= t + 300:
            raise TimeoutError
        place.mkdir(exist_ok=True)
        orig = place / "past.npz"
        save(orig, g=past)
        p = place / f"{t}.w16"
        p.write_bytes(payload)
        call = place / "decision.json"
        announce(
            call,
            dict(t=t, book=self.book, codes=data, hex=payload.hex(), source=digest(orig), assets=NEW),
        )
        stamp = now()
        local = time.time_ns() // 1_000_000
        valid = t * 1000 <= min(stamp, local) and max(stamp, local) < (t + 300) * 1000
        row = dict(
            **read(call),
            hash=digest(call),
            delay=max(stamp, local) - t * 1000,
            issued_ms=stamp,
            local_ms=local,
            valid=valid,
            status="issued",
        )
        announce(place / "issued.json", row)
        if not valid:
            raise TimeoutError
        self.success += 1
        self.message = "已在窗口开始前写入，将在到期后读取结果。"
        print("5-bit", iso(t), payload.hex(), "issued in", row["delay"] / 1000, "s", flush=True)

    def create(self):
        with self.lock:
            if self.busy:
                return False
            self.busy = True
            self.target = None
            self.message = "正在读取交易所时间。"
        Thread(target=self.run, daemon=True).start()
        return True

    def run(self):
        try:
            stamp = now() // 1000
            t = stamp // 300 * 300
            if stamp - t >= 210 or (self.path / str(t) / "issued.json").exists():
                t += 300
            self.target = t
            self.message = "等下一根五分钟行情闭合，预留至少 90 秒取数。"
            while not self.stop.wait(max(0, t + 3 - time.time())):
                if time.time() >= t + 300:
                    raise TimeoutError
                try:
                    if now() >= 1000 * t:
                        self.issue(t)
                        return
                except TimeoutError:
                    raise
                except Exception as e:
                    self.message = "行情暂时不完整，窗口开始前会重试。" + type(e).__name__
                    print("batch", iso(t), repr(e)[:140], flush=True)
                if self.stop.wait(6):
                    return
        except TimeoutError:
            self.message = "取数超过时限，这次没有有效预报。"
        except Exception as e:
            self.message = "未读到交易所时间，请确认公共行情连接。" + type(e).__name__
        finally:
            self.busy = False

    def settle(self, row):
        t = row["t"]
        if time.time() < t + 3902 or now() < (t + 3900) * 1000:
            return
        place = self.path / str(t)
        if row["hash"] != digest(place / "decision.json") or row["source"] != digest(place / "past.npz"):
            raise ValueError("input changed")
        future = get_cells(t, t + 3900)
        with np.load(place / "past.npz") as f:
            values = result(np.concatenate([f["g"], future], axis=1), row["codes"])
        file = place / "future.npz"
        save(file, g=future)
        announce(place / "outcome.json", dict(**values, received_ms=now(), market=digest(file)))
        print("5-bit", iso(t), "matured", flush=True)

    def monitor(self):
        # Pending real forecasts can close after the local service has been restarted.
        while not self.stop.is_set():
            self.notice = ""
            for row in self.rows():
                if row["status"] != "issued":
                    continue
                try:
                    self.settle(row)
                except Exception as exc:
                    self.notice = "到期行情暂缺，稍后重取。" + type(exc).__name__
                    print("settlement", repr(exc)[:140], flush=True)
                if self.stop.is_set():
                    return
            self.stop.wait(20)

    def ticket(self, t):
        row = next(r for r in self.rows() if r["t"] == t)
        for key in ("past", "future"):
            f = self.path / str(t) / (key + ".npz")
            if f.exists():
                with np.load(f) as z:
                    row[key] = z["g"].tolist()
        return row

    def status(self):
        rows = list(self.rows())
        settled = [r for r in rows if r["status"] == "settled"]
        spaced = []
        for r in reversed(settled):
            if not spaced or spaced[-1]["t"] + 3600 <= r["t"]:
                spaced.append(r)
        return dict(
            rounds=rows,
            assets=NEW,
            issued=len(rows),
            busy=self.busy,
            message=self.message,
            target=self.target,
            note=self.notice,
            all=summary(settled),
            hours=summary(spaced),
        )
