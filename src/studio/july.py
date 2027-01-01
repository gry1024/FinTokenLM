"""Make the independent reader and the interactive copy from the exact same archived bytes."""

from __future__ import annotations
from pathlib import Path
import base64, json, sys, csv, gzip

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from studio.archive import emit
from meaning.transfer.mail import FILES
from meaning.transfer.read import HERE, WIDTHS


def names():
    return ["W", "C", "V", "D", "S", "H", "P", "Q", *WIDTHS]


def string(name):
    return base64.b64encode((FILES / name).read_bytes()).decode("ascii")


def standalone():
    doc = (HERE / "desk.tpl").read_text(encoding="utf-8")
    doc = doc.replace("__READER__", (HERE / "reader.js").read_text(encoding="utf-8"))
    doc = doc.replace("__ARCHIVE__", string("W.q22"))
    target = ROOT / "season.html"
    target.write_text(doc, encoding="utf-8")
    print(
        target.name,
        target.stat().st_size,
        "bytes",
        len(gzip.compress(target.read_bytes(), mtime=0)),
        "gzipped",
    )


def public():
    d = json.loads((HERE / "report.json").read_text())
    doc = dict(
        files={k: string(k + ".q22") for k in names()},
        n=d["n"],
        active=d["active"],
        tests=d["primary"],
        figures=d["scores"],
        sizes=d["width"],
    )
    print("july", emit("july", doc))
    print("answers", emit("july-check", dict(answers=string("market.y22"))))


if __name__ == "__main__":
    standalone()
    public()
