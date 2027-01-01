"""Export a network-free receiver. No embedded example or realized prices."""

from pathlib import Path
import json, hashlib, re

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"


def build():
    # The only inputs are the released inference artifacts, UI strings, and
    # runtime code. No report, examples, or recorded forecast data enter.
    text = (SITE / "data/model.js").read_text()
    model = json.loads(text.removeprefix("globalThis.QModel=").rstrip(";\n"))
    model["nets"] = {k: model["nets"][k] for k in ("word", "base")}
    data = (SITE / "app/base.js").read_text()
    captions = re.search(r'const captions\s*=\s*"([^"]+)"', data).group(1).split()
    book = json.loads((ROOT / "experiments/glossary/words.json").read_text())
    names = [w["title"] for w in book["words"]]
    assert len(captions) == len(names) == 32
    packet = (SITE / "app/packet.js").read_text()
    lexid = hashlib.sha256((ROOT / "src/language/weights/lexicon.npz").read_bytes()).hexdigest()[:16]
    assert lexid in packet
    payload = "const ShortWords=" + json.dumps(captions, ensure_ascii=False) + ";\n"
    payload += "const WordNames=" + json.dumps(names, ensure_ascii=False) + ";\n"
    payload += "const QModel=" + json.dumps(model, separators=(",", ":")) + ";\n"
    for name in ("packet", "inference", "receiver"):
        payload += (SITE / f"app/{name}.js").read_text() + "\n"
    shell = (ROOT / "src/browser/reader.html.in").read_text()
    out = ROOT / "reader.html"
    out.write_text(shell.replace("$INLINE$", payload).replace("$LEXICON$", lexid))
    print(out.name, out.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
