"""Local, explicit live sessions on the same clock as the research archive.

Nothing in this module mutates the study. The workstation can be stopped and
reopened. It only creates a forecast if its target has not started. When an
already issued forecast closes while offline, the outcome may be filled in
from the exchange after restarting, with its actual retrieval time.
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Event, Lock, Thread
from contextlib import closing, contextmanager
import json
import sqlite3
import time
import traceback

import numpy as np

from engine import feed
from engine.grid import grid
from engine.market import BASE, CACHE, ROOT, GATE, blocks, iso
from engine.codec import AT
from engine.prospect import read
from studio.archive import ARM, block, typed, text
from tape import pack


def snap(**data):
    stream = BytesIO()
    np.savez_compressed(stream, **data)
    return stream.getvalue()


def load(blob):
    with np.load(BytesIO(blob), allow_pickle=False) as z:
        return dict(z)


def history_from_study(symbol, end):
    """Read only the closed input packets. No outcomes or forecasts needed."""
    folder = ROOT / "data/live" / "data"
    parts = []
    cutoff = end
    for p in sorted(folder.glob("*.npz"), reverse=True):
        if not p.stem.isdecimal() or int(p.stem) > cutoff:
            continue
        right = int(p.stem)
        if right <= end - 90000 or (parts and right < cutoff):
            break
        packet = feed.arrays(p)
        names = list(packet["assets"])
        if symbol not in names:
            break
        g = packet["g"][names.index(symbol)]
        if (g[-1, 0] + 1) * 15 != right:
            break
        parts.append(g)
        cutoff = int(g[0, 0]) * 15
        if cutoff <= end - 90000:
            break
    return np.concatenate(parts[::-1]) if parts else None


def closed(symbol, start, end, progress=None):
    """Binance 1s records plus an independent 1m reconciliation."""
    if end - start <= 900:
        return feed.fetch(symbol, start, end)[0]
    todo = [
        (symbol, d, t, min(t + width, end))
        for d, width in (("1s", 900), ("1m", 54000))
        for t in range(start, end, width)
    ]
    pieces = {"1s": [], "1m": []}
    with ThreadPoolExecutor(4) as pool:
        for k, (args, chunk) in enumerate(zip(todo, pool.map(lambda a: feed.page(*a), todo)), 1):
            pieces[args[1]].append(chunk)
            if progress:
                progress(f"正在核对 {symbol} 历史行情　{k} / {len(todo)}")
    return grid(np.concatenate(pieces["1s"]), np.concatenate(pieces["1m"]))


def interval(g, start, end):
    left = int(g[0, 0]) * 15
    if left > start or left + len(g) * 15 < end:
        return None
    return g[(start - left) // 15 : (end - left) // 15]


def advance(symbol, t, prev, progress):
    start = t - 90000
    tail = prev
    if tail is None or int(tail[-1, 0]) * 15 + 15 < start:
        tail = history_from_study(symbol, t)
    if tail is not None:
        begin = int(tail[0, 0]) * 15
        stop = begin + len(tail) * 15
        if begin <= start and stop > start:
            old = interval(tail, start, min(stop, t))
            g = old if stop >= t else np.concatenate([old, closed(symbol, stop, t, progress)])
        elif t >= stop > begin > start:
            before = closed(symbol, start, begin, progress)
            g = np.concatenate(
                [before, tail] + ([closed(symbol, stop, t, progress)] if t > stop else [])
            )
        else:
            g = closed(symbol, start, t, progress)
    else:
        g = closed(symbol, start, t, progress)
    if len(g) != 6000 or int(g[0, 0]) * 15 != start or not (np.diff(g[:, 0]) == 1).all():
        raise ValueError("行情不连续，已跳过本轮")
    return g


def resolve(history, target, units, lex):
    """Figure the realized path without leaking the five-minute buffer into RV."""
    from language.tape import prepare

    assert len(target) == 260 and len(history) == 6000
    c = target[19:, 4]
    r = np.diff(np.log(c)) * 1e4
    rv = np.linalg.norm(r)
    b, ts = blocks(np.concatenate([history[-260:], target]))
    x, k, _, code = prepare(b, ts, units)
    w = lex.encode(x[-13:], k[-13:])[3]
    seq = np.column_stack((code[-13:], w)).astype("u1")
    truth = dict(
        seq=seq[None],
        returns=r.reshape(1, 12, 20).sum(2),
        rv=np.linalg.norm(r.reshape(1, 12, 20), axis=2),
        count=target[20:, 5].reshape(1, 12, 20).sum(2).astype("i4"),
    )
    return dict(
        rv=rv,
        net=r.sum(),
        n=int(target[20:, 5].sum()),
        start=c[0],
        end=c[-1],
        cross=bool(rv > GATE * units[0]),
    ), truth


class Notebook:
    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "forecasts.sqlite3"
        with self.db() as conn:
            conn.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS issues (
              asset TEXT, origin INTEGER, info TEXT NOT NULL,
              market BLOB NOT NULL, pred BLOB NOT NULL, PRIMARY KEY(asset,origin)
            );
            CREATE TABLE IF NOT EXISTS answers (
              asset TEXT, origin INTEGER, info TEXT NOT NULL, truth BLOB NOT NULL,
              PRIMARY KEY(asset,origin)
            );
            """)

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            with conn:
                yield conn

    def list(self, asset=None):
        sql = """SELECT i.info,a.info FROM issues i LEFT JOIN answers a
                 USING (asset,origin) WHERE i.info IS NOT NULL"""
        with self.db() as c:
            return [
                dict(json.loads(m), actual=json.loads(a) if a else None)
                for m, a in c.execute(
                    sql + (" AND i.asset=?" if asset else "") + " ORDER BY i.origin DESC",
                    (asset,) if asset else (),
                )
            ]

    def row(self, asset, t):
        with self.db() as c:
            r = c.execute(
                """SELECT i.info,i.market,i.pred,a.info,a.truth FROM issues i
                LEFT JOIN answers a USING (asset,origin) WHERE i.asset=? AND i.origin=?""",
                (asset, t),
            ).fetchone()
        if r is None:
            raise KeyError("本机未找到这份预报")
        return json.loads(r[0]), r[1], r[2], json.loads(r[3]) if r[3] else None, r[4]

    def details(self, asset, t, include_raw=False):
        info, data, pred, answer, truth = self.row(asset, t)
        raw = load(pred)
        values = load(truth) if truth else {}
        out = dict(
            info=info,
            pred=block(raw),
            answer=answer,
            actual={k: typed(v) for k, v in values.items() if k != "grid"} if values else None,
        )
        if include_raw:
            out["past_15s"] = load(data)["g"]
            out["future_15s"] = values.get("grid")
        return out

    def latest(self, asset):
        with self.db() as c:
            r = c.execute(
                "SELECT market FROM issues WHERE asset=? ORDER BY origin DESC LIMIT 1", (asset,)
            ).fetchone()
        return load(r[0])["g"] if r else None

    def known(self, a, t):
        with self.db() as c:
            return bool(c.execute("SELECT 1 FROM issues WHERE asset=? AND origin=?", (a, t)).fetchone())

    def pending(self):
        with self.db() as c:
            return c.execute("""SELECT i.asset,i.origin FROM issues i LEFT JOIN answers a
                   USING(asset,origin) WHERE a.info IS NULL AND json_extract(i.info,'$.valid')=1
                   ORDER BY i.origin""").fetchall()

    def stage(self, info, data, pred):
        # Sync the inputs and forecast to disk before requesting exchange time.
        # Crash before signing leaves an invalid row, never a retroactive call.
        with self.db() as c:
            c.execute(
                "INSERT INTO issues VALUES(?,?,?,?,?)",
                (info["asset"], info["t"], text(info), data, pred),
            )

    def finish(self, info):
        with self.db() as c:
            c.execute(
                "UPDATE issues SET info=? WHERE asset=? AND origin=?",
                (text(info), info["asset"], info["t"]),
            )

    def settle(self, a, t, info, truth):
        with self.db() as c:
            c.execute("INSERT INTO answers VALUES(?,?,?,?)", (a, t, text(info), truth))


class Stream:
    def __init__(self, folder=CACHE / "workstation", limit=0):
        self.log = Notebook(Path(folder))
        self.units = read(ROOT / "src/models/units.json")
        self.cache = {}
        self.model = None
        self.signal = Event()
        self.shutdown = Event()
        self.lock = Lock()
        self.focus = None
        self.observed = dict(status="选择一个市场开始", error="", time=0, quotes={}, missed=[])
        self.limit = limit
        self.issued = 0
        self.thread = Thread(target=self.run, name="local-market", daemon=True)

    def set(self, **keys):
        with self.lock:
            self.observed.update(keys)

    def note(self, message):
        self.set(status=message)

    def follow(self, a):
        if a is not None and a not in BASE:
            raise ValueError("该市场不在已标定的 16 个交易对里")
        with self.lock:
            self.focus = a
            self.observed.update(status="连接交易所" if a else "已停止签发，等待在途预测结算", error="")
        self.signal.set()

    def status(self, a=None):
        with self.lock:
            s = dict(self.observed, focus=self.focus)
        s.update(markets=BASE, requested=a, records=self.log.list(a), pending=self.log.pending())
        return s

    def boot(self):
        if self.model is None:
            self.note("载入词典和七组模型")
            import torch
            from language.reader import Reader

            torch.set_num_threads(2)
            self.model = Reader(self.units)
        return self.model

    def clock(self):
        ms = feed.now()
        self.set(time=ms, received=int(time.time() * 1000))
        return ms

    def issue(self, a, t):
        if self.log.known(a, t):
            self.note("监测中")
            return
        self.note(f"读取 {a} 的闭合行情")
        if a not in self.cache:
            self.cache[a] = self.log.latest(a)
        g = advance(a, t, self.cache[a], self.note)
        self.cache[a] = g
        if a != self.focus:
            return
        self.note("编码 288 组行为并续写 384 条路径")
        started = time.monotonic()
        from studio import watch

        reader = self.boot()
        res = reader.forecast({a: g})
        watch_info = watch.forecast(reader, g, res)
        if a != self.focus:
            return
        if int(res["origin"]) != t:
            raise ValueError("最后一个已收盘时点不匹配")
        ms = int(1000 * (time.monotonic() - started))
        data = snap(g=g)
        pred = snap(**res, watch_json=np.frombuffer(text(watch_info).encode("utf-8"), dtype="u1"))
        payload = pack(t, a, self.units[a], res["context"][0])
        info = dict(
            asset=a,
            t=t,
            valid=False,
            issued=0,
            ms=ms,
            draws=int(res["draws"]),
            u=self.units[a],
            gate=self.units[a][0] * GATE,
            close=float(g[-1, 4]),
            tail=int(res["context"][0, -1, 3]),
            p={k: res[k][0, AT] for k in ARM},
            ar=res["word_ar_prob"][0],
            up=res["word_ar_up"][0],
            data=sha256(data).hexdigest(),
            hash=sha256(pred).hexdigest(),
            packet=sha256(payload).hexdigest(),
            watch=watch_info,
        )
        self.log.stage(info, data, pred)
        issued = self.clock()
        info.update(issued=issued, valid=t * 1000 <= issued < (t + 300) * 1000)
        self.log.finish(info)
        print(
            iso(t),
            a,
            "forecast",
            info["valid"],
            round(issued / 1000 - t, 1),
            "s",
            info["hash"],
            flush=True,
        )
        if info["valid"]:
            self.issued += 1
            self.note("监测中")
            if self.limit and self.issued >= self.limit:
                self.follow(None)
        else:
            self.note("本轮已迟，等待下一轮")

    def close(self, asset, t):
        model = self.boot()
        info, data, _, _, _ = self.log.row(asset, t)
        hist = load(data)["g"]
        cached = self.cache.get(asset)
        target = interval(cached, t, t + 3900) if cached is not None else None
        if target is None:
            target = closed(asset, t, t + 3900)
        if int(target[0, 0]) * 15 != t or not (np.diff(target[:, 0]) == 1).all():
            raise ValueError("尚未取到完整的结算行情")
        result, truth = resolve(hist, target, np.asarray(info["u"]), model.lex)
        if "watch" in info:
            from studio import watch

            result["watch"] = watch.resolve(hist, target, info["gate"])
        payload = snap(**truth, grid=target)
        asof = self.clock()
        if asof < (t + 3900) * 1000:
            raise ValueError("目标时段尚未收盘")
        result.update(asof=asof, hash=sha256(payload).hexdigest(), forecast=info["hash"])
        self.log.settle(asset, t, result, payload)
        print(iso(t), asset, "settled", round(float(result["rv"]), 4), flush=True)
        return result

    def quote(self, a, ms):
        p = feed.request("ticker/price", symbol=a + "USDT")
        if p["symbol"] != a + "USDT":
            raise ValueError("行情代码不一致")
        with self.lock:
            self.observed["quotes"] = {
                **self.observed["quotes"],
                a: dict(price=float(p["price"]), asof=ms),
            }

    def run(self):
        while not self.shutdown.is_set():
            self.signal.clear()
            try:
                a = self.focus
                pending = self.log.pending()
                if a is None and not pending:
                    self.set(status="请选择市场开始" if not self.issued else "在途预测已结清", error="")
                    self.signal.wait(60)
                    continue
                now = self.clock()
                t = (now - 1500) // 300000 * 300
                if a:
                    if now < (t + 300) * 1000:
                        self.issue(a, t)
                    self.quote(a, now)
                for asset, when in pending:
                    if now < (when + 3900) * 1000 + 1500 or self.signal.is_set():
                        break
                    self.close(asset, when)
                self.set(error="")
                # Align with the exchange's observed clock, even if the PC is skewed.
                wait = (t + 300 + 1.7) - now / 1000
                pause = max(0.3, min(12 if self.focus else 45, wait))
            except Exception as e:
                traceback.print_exc()
                self.set(error=str(e).splitlines()[0][:180], status="行情暂不可用，稍后再试")
                pause = 18
            self.signal.wait(pause)

    def stop(self):
        self.shutdown.set()
        self.signal.set()
