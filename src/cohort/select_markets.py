"""Historical USDT spot sample. See docs/历史抽样.md for the pre-specified rule.
Only directory entries and the April 2025 daily and minute files are read.
"""

from __future__ import annotations
import sys, io, re, time, os, json, gzip, threading
from concurrent.futures import ThreadPoolExecutor
from threading import local
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import requests
from engine.market import CACHE, ROOT, SOURCE, NEW, SPARE, utc
from study.stats import write

HOME = CACHE / "cohort"
OUT = ROOT / "src/cohort" / "records"
EXCLUDE = set(SOURCE + NEW + SPARE + ["ANKR", "POLYX"])
SALT = "PKUQuantLLM-2025Q2-fresh-v1:"
INDEX = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/"
ARCHIVE = "https://data.binance.vision/data/spot/monthly/"
RNG = local()


class Missing(FileNotFoundError):
    pass


def get(url, params=None):
    if not hasattr(RNG, "session"):
        RNG.session = requests.Session()
    for k in range(6):
        try:
            answer = RNG.session.get(url, params=params, timeout=(10, 40))
            if answer.status_code == 404:
                raise Missing(url)
            if answer.status_code in (418, 429):
                time.sleep(max(int(answer.headers.get("Retry-After", 60)), 1))
            answer.raise_for_status()
            return answer.content
        except requests.RequestException:
            if k >= 5:
                raise
            time.sleep(min(20, 2**k))


def universe():
    target = OUT / "directory.json"
    if target.exists():
        return json.loads(target.read_text())["symbols"]
    params = {"prefix": "data/spot/monthly/klines/", "max-keys": 1000, "delimiter": "/"}
    names = set()
    pages = []
    while True:
        payload = get(INDEX, params)
        doc = ET.fromstring(payload)
        ns = {"d": "http://s3.amazonaws.com/doc/2006-03-01/"}
        labels = doc.findall("d:CommonPrefixes/d:Prefix", ns)
        for label in labels:
            market = label.text.split("/")[-2]
            if re.fullmatch(r"[A-Z0-9]{1,20}USDT", market):
                names.add(market[:-4])
        pages.append(
            dict(marker=params.get("marker", ""), count=len(labels), sha256=sha256(payload).hexdigest())
        )
        if doc.find("d:IsTruncated", ns).text != "true":
            break
        params["marker"] = doc.find("d:NextMarker", ns).text
    write(target, dict(retrieved=int(time.time()), pages=pages, symbols=sorted(names)))
    return sorted(names)


def url(s, kind, date):
    channel = "trades" if kind == "trades" else "klines"
    suffix = "" if channel == "trades" else kind + "/"
    name = f"{s}USDT-{kind}-{date}.zip"
    return ARCHIVE + channel + "/" + s + "USDT/" + suffix + name


def file(s, kind, date, dest):
    link = url(s, kind, date)
    target = dest / link.split("/")[-1]
    dest.mkdir(parents=True, exist_ok=True)
    check = target.with_suffix(".zip.CHECKSUM")
    miss = target.with_suffix(".absent")
    if miss.exists():
        raise Missing(link)
    if not check.exists():
        try:
            raw = get(link + ".CHECKSUM")
        except Missing:
            try:
                get(link)
            except Missing:
                miss.write_text("404 " + str(int(time.time())))
                raise
            raise RuntimeError("missing checksum for " + link)
        check.write_bytes(raw)
    ref = check.read_text().strip().split()[0]
    if not target.exists():
        data = get(link)
        if sha256(data).hexdigest() != ref:
            raise ValueError("bad archive " + link)
        t = target.with_suffix(".tmp")
        t.write_bytes(data)
        t.replace(target)
    return target, ref


def rows(path, cols=(0, 1, 2, 3, 4, 7, 8, 10, 6)):
    with ZipFile(path) as z, z.open(path.stem + ".csv") as f:
        return np.loadtxt(f, delimiter=",", usecols=cols, ndmin=2)


def assess(sym, epoch="2025-04", home=HOME):
    divisor = 1000 if epoch < "2025-01" else 10**6
    x = dict(asset=sym, accepted=False)

    def fail(why):
        x["reason"] = why
        return x

    try:
        day, sha = file(sym, "1d", epoch, home / "index")
    except Missing:
        return fail("absent_daily")
    x["daily"] = sha
    d = rows(day)
    t0 = utc(epoch + "-01")
    if not np.array_equal(d[:, 0] // divisor, t0 + 86400 * np.arange(30)):
        return fail("partial_daily")
    x.update(quote=float(d[:, 5].sum()), count=int(d[:, 6].sum()))
    if (d[:, 6] < 1).any() or x["quote"] < 3.0e6:
        return fail("turnover")
    try:
        m, sha = file(sym, "1m", epoch, home / "index")
    except Missing:
        return fail("absent_minute")
    x["minute"] = sha
    z = rows(m, (0, 4, 8))
    if not np.array_equal(z[:, 0] // divisor, t0 + 60 * np.arange(43200)):
        return fail("partial_minute")
    move = np.diff(np.log(z[:, 1]), prepend=np.log(d[0, 1])) * 1.0e4
    hourly = np.linalg.norm(move.reshape(-1, 60), axis=1)
    x.update(
        median5=float(np.median(z[:, 2].reshape(-1, 5).sum(1))), median_hour=float(np.median(hourly))
    )
    if x["median5"] < 5 or x["median_hour"] < 5:
        return fail("thin")
    x["accepted"] = True
    x["reason"] = "selected"
    return x


def select():
    all_names = universe()
    candidates = sorted(
        set(all_names) - EXCLUDE, key=lambda s: sha256((SALT + s + "USDT").encode()).digest()
    )
    print("candidates", len(candidates), flush=True)
    log = []
    chosen = []
    with ThreadPoolExecutor(3) as pool:
        for start in range(0, len(candidates), 6):
            for row in pool.map(assess, candidates[start : start + 6]):
                log.append(row)
                if row["accepted"]:
                    chosen.append(row["asset"])
                if len(chosen) == 32:
                    break
            print(len(log), len(chosen), " ".join(chosen[-4:]), flush=True)
            if len(chosen) == 32:
                break
    if len(chosen) != 32:
        raise ValueError("insufficient archives")
    write(OUT / "markets.json", dict(assets=chosen, screen=log, salt=SALT, excluded=sorted(EXCLUDE)))
    print("selected", " ".join(chosen), flush=True)


if __name__ == "__main__":
    select()
