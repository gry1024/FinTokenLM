"""Fetch four public daily spot archives and both Binance SHA-256 sidecars."""
from pathlib import Path
import hashlib
import subprocess
import csv

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
DAYS = {"FIL": "2025-10-10", "PORTAL": "2026-12-13"}


def files():
    for asset, day in DAYS.items():
        sym = asset + "USDT"
        yield asset, "Binance", f"https://data.binance.vision/data/spot/daily/trades/{sym}/{sym}-trades-{day}.zip"
        yield asset, "Bybit", f"https://public.bybit.com/spot/{sym}/{sym}_{day}.csv.gz"


def get(url):
    dest = RAW / url.rsplit("/", 1)[1]
    if not dest.exists():
        temp = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(["curl", "--proto", "=https", "-fsSL", "--max-time", "120",
                        "--retry", "2", url, "-o", str(temp)], check=True)
        temp.replace(dest)
    return dest


def main():
    RAW.mkdir(exist_ok=True)
    card = HERE / "sources.csv"
    records = []
    for asset, venue, url in files():
        path = get(url)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = ""
        if venue == "Binance":
            expected = get(url + ".CHECKSUM").read_text().strip().split()[0]
            if digest != expected:
                raise ValueError("Binance archive and CHECKSUM differ")
        data = dict(asset=asset, venue=venue, date=DAYS[asset], size=path.stat().st_size,
                    sha256=digest, official_sha256=expected, url=url)
        records.append(data)
        print(path.name, digest, flush=True)
    if card.exists():
        with card.open(encoding="utf8",newline="") as f:
            for row in csv.DictReader(f):
                if not any(row["url"] == z["url"] and row["sha256"] == z["sha256"] for z in records):
                    raise ValueError("Archive changed since the first study " + row["url"])
    else:
        with card.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    main()
