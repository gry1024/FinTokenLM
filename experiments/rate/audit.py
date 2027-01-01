"""Offline consistency checks for the bundled snapshot using only the Python standard library."""

import argparse
import csv
import json
from pathlib import Path


def verify(ok, detail):
    if not ok:
        raise ArithmeticError(detail)


def close(x, y, k, tol=5e-6):
    verify(abs(float(x) - float(y)) <= tol, f"{k} {x} {y}")


def frame(doc):
    bitstream = "".join(format(b, "08b") for b in bytes.fromhex(doc["payload_hex"]))
    fields = doc["tables"]
    for i, (name, levels) in enumerate(zip(doc["assets"], doc["side"])):
        code = int(bitstream[5 * i : 5 * i + 5], 2)
        verify(doc["words"][i] == code, name)
        r = code >> 2
        n = ((code & 3) << 1) + (r & 1)
        for j, c in enumerate((r, n)):
            close(fields[j][levels[j]][c], doc["forecast"]["P5"][i][j], name, 1e-12)
    print(doc["issued"], len(doc["assets"]), "markets in", len(bitstream) // 8, "bytes")
    for j, task in enumerate(("risk", "speed")):
        expected = sum(x[j] for x in doc["forecast"]["P5"])
        realized = sum(x[j] for x in doc["truth"])
        print(task, "predicted", round(expected, 3), "realized", realized)


def validate(path):
    def load(name):
        with (path / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    reports = json.loads((path / "rate.json").read_text())
    scores = {(r["group"], r["name"]): r for r in load("widths")}
    months = load("months")
    parts = {}
    for row in months:
        parts.setdefault((row["group"], row["name"]), []).append(row)
    for (g, k), record in scores.items():
        ref = scores[g, "none"]
        for axis in ("risk", "speed"):
            b = axis + "_brier"
            close(record[axis], 100 * (1 - float(record[b]) / float(ref[b])), (g, k, axis))
            if (g, k) in parts:
                subtotal = sum(float(r[b]) * int(r["rows"]) for r in parts[g, k])
                close(record[b], subtotal / int(record["rows"]), (g, k, b), 2.0e-9)
        close(
            record["mean"],
            0.5 * (float(record["risk"]) + float(record["speed"])),
            (g, k, "average"),
        )
        pub = sum(int(record[c]) for c in ("wire", "encoder", "reader0", "reader1"))
        verify(pub == int(record["shared"]), (g, k, "publication"))
        if k in reports["panels"][g]["models"]:
            web = reports["panels"][g]["models"][k]
            close(record["mean"], web["mean"], (g, k, "browser score"))
            close(pub / int(record["rows"]), web["shared_per_row"], (g, k, "browser size"))
    for item in load("reviews"):
        g = item["group"]
        b = item["axis"] + "_top3"
        value = 100 * (float(scores[g, "P5"][b]) - float(scores[g, item["comparison"]][b]))
        close(value, item["extra_per_100h"], (g, b))
    rows = load("decisions")
    for width in sorted({r["block"] for r in rows}):
        links = [r for r in rows if r["block"] == width]
        previous = 0.0
        for i, r in enumerate(sorted(links, key=lambda a: float(a["p"]))):
            p = max(float(r[axis + "_p"]) for axis in ("risk", "speed", "mean"))
            close(p, r["p"], width, 1e-12)
            previous = min(1.0, max(previous, p * (len(links) - i)))
            close(previous, r["holm"], width, 1e-12)
    print(
        len(scores),
        "method-panel rows,",
        len(months),
        "monthly rows,",
        len(rows),
        "retention tests.",
    )
    frame(json.loads((path / "frame.json").read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", type=Path, default=Path(__file__).resolve().parent / "snapshot"
    )
    validate(parser.parse_args().folder)
