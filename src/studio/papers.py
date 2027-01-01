"""Make the optional, offline reading view from the actual Markdown files.

Run with Pandoc 2.9+ when editing the report. The workstation and replay do
not require Pandoc, Python Markdown or an internet connection to display it.
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import html
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from studio.archive import emit


def convert(path):
    raw = path.read_bytes()
    source = raw.decode("utf-8")
    source = re.sub(r"(?m)^</?details>\s*$", "", source)
    source = re.sub(r"<summary>(.*?)</summary>", r"### \1", source)
    flavor = "gfm-raw_html"
    if "$$" in source:
        flavor = "markdown-raw_html-raw_tex-implicit_figures-simple_tables-multiline_tables-grid_tables-smart+pipe_tables+tex_math_dollars+gfm_auto_identifiers"
    body = subprocess.run(
        ["pandoc", "--from=" + flavor, "--to=html5", "--no-highlight", "--mathml", "--wrap=none"],
        input=source.encode("utf-8"),
        stdout=subprocess.PIPE,
        check=True,
    ).stdout.decode("utf-8")
    name = path.relative_to(ROOT).as_posix()
    match = re.search("<h1[^>]*>(.*?)</h1>", body, re.S)
    title = html.unescape(re.sub("<[^>]+>", "", match[1])) if match else name
    return name, dict(title=title, html=body, hash=sha256(raw).hexdigest(), size=len(raw))


def build():
    paths = [
        p
        for p in sorted(ROOT.rglob("*.md"))
        if not any(k.startswith(".") for k in p.relative_to(ROOT).parts)
    ]
    with ThreadPoolExecutor(2) as pool:
        data = dict(pool.map(convert, paths))
    print(len(data), "documents", emit("papers", data), "bytes", flush=True)


if __name__ == "__main__":
    build()
