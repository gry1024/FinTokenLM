"""Reproduce the headline comparisons from the shipped daily tables and cases only."""
from pathlib import Path
import csv
import json
import math
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

OUT = Path(__file__).resolve().parent / "results"


def rows(key, **filters):
    with (OUT / (key + ".csv")).open(encoding="utf8", newline="") as stream:
        for r in csv.DictReader(stream):
            if all(r[k] == v for k, v in filters.items()):
                yield r


def close(value, reference, tol=1e-7):
    if not math.isclose(value, float(reference), rel_tol=tol, abs_tol=tol):
        raise ValueError(f"computed {value} vs. recorded {reference}")


def panel(sample, span):
    day = list(rows("risk_daily", sample=sample))
    pairs = list(rows("effects", sample=sample, family="mixed"))
    if len(pairs) != 7:
        raise ValueError("expected seven primary comparisons")
    arms = [r["candidate"] for r in pairs]
    refs = [r["reference"] for r in pairs]
    sums = lambda keys: np.array([[float(r[k]) for k in keys] for r in day])
    baseline, candidate = sums(refs), sums(arms)
    n = sum(int(r["n"]) for r in day)
    print(f"\n{sample}: {n:,} asset-hours. Positive means less tracking error.")
    # Same circular date draws as the original analysis, now summing the
    # selected dates directly. No resampling of individual markets.
    rng = np.random.default_rng(991271 + span)
    draws = np.empty((20000, len(pairs)))
    length = len(day)
    for i in range(0, len(draws), 512):
        batch = draws[i:i+512]
        start = rng.integers(length, size=(len(batch), math.ceil(length / span)))
        days = ((start[:, :, None] + np.arange(span)) % length).reshape(len(batch), -1)
        ix = days[:, :length]
        batch[:] = 100 * (1 - candidate[ix].sum(axis=1) / baseline[ix].sum(axis=1))
    lower, upper = np.quantile(draws, [.025 / 14, 1 - .025 / 14], axis=0)
    for j, r in enumerate(pairs):
        loss = candidate[:, j].sum() / n
        ref_loss = baseline[:, j].sum() / n
        gain = 100 * (1 - loss / ref_loss)
        for v, key in ((loss, "candidate_track"), (ref_loss, "ref_track"), (gain, "percent"),
                       (lower[j], "main_percent_adjusted_low"), (upper[j], "main_percent_adjusted_high")):
            close(v, r[key])
        print(f"  {arms[j]:>4s} vs {refs[j]:6s}  {gain:+6.2f}%  [{lower[j]:+6.2f}, {upper[j]:+6.2f}]")
    for key in ("R", "R+W", "R+vol", "trade"):
        filters = dict(sample=sample, family="mixed", model=key)
        ledger = list(rows("account_daily", **filters))
        out = next(rows("execution", scenario="delayed", **filters))
        if sum(int(r["hours"]) for r in ledger) * 16 != n:
            raise ValueError("different schedules")
        net = float(ledger[-1]["nav"]) / 10000 - 1
        turnover = sum(float(r["turnover"]) for r in ledger)
        fees = sum(float(r["paid"]) for r in ledger)
        for v, k in ((net, "net"), (turnover, "turnover"), (fees, "fee_USDT")):
            close(v, out[k])
        print(f"  {key:6s}  return {net:+.2%}  turnover {turnover:.1f}x  fees {fees:.2f} USDT")


def case(row):
    c = row["moments"]
    def size(p):
        m = (1-p)*c["m0"] + p*c["m1"]
        s = (1-p)*c["s0"] + p*c["s1"]
        return min(1., m / s)
    risk = row["models"]["R+W"]
    base = row["models"]["R"]
    prior = row["table_prior"]
    p = (risk["events"] + prior * base["events"] / base["support"]) / (risk["support"] + prior)
    close(p, risk["p"])
    rv = math.sqrt(sum(q["rv_bp"]**2 for q in row["steps"] if 5 < q["offset"] <= 65))
    close(rv, row["actual_bp"])
    close(size(p), risk["a"])
    close(size(p) * rv / row["gate_bp"], risk["used"])
    close(size(1) * rv / row["gate_bp"], row["min_used"])
    print(f'{row["asset"]:6s}  p {p:.2%}  position {size(p):.2%}  budget used {risk["used"]:.2f}x')


if __name__ == "__main__":
    panel("history", 7)
    panel("blind", 3)
    print()
    for item in json.loads((OUT / "cases.json").read_text(encoding="utf8"))["cases"]:
        case(item)
