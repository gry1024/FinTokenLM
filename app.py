"""Run the workstation on this machine. Ctrl+C stops it.

python app.py
python app.py --asset ATOM --calls 2 --finish
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent
for _d in ("src", "data", "experiments"):
    _p = str(_ROOT / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from argparse import ArgumentParser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit, parse_qs

from engine.market import ROOT, CACHE, BASE
from studio.archive import text
from studio.ranked import workstation
from studio.batches import Batches


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if not self.path.startswith("/api/") and str(args[1]) != "200":
            super().log_message(fmt, *args)

    @property
    def url(self):
        return urlsplit(self.path)

    def reply(self, obj, status=200):
        payload = text(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def list_directory(self, path):
        self.send_error(404)

    def do_GET(self):
        if not self.url.path.startswith("/api/"):
            return super().do_GET()
        which = self.url.path[5:]
        args = {k: v[0] for k, v in parse_qs(self.url.query).items()}
        symbol = args.get("asset")
        desk = self.server.desk
        if symbol and symbol not in BASE:
            return self.reply({"error": "未标定的市场"}, 400)
        if which == "health":
            return self.reply(dict(quantllm=True, markets=BASE, focus=desk.focus))
        if which == "live":
            return self.reply(desk.status(symbol))
        if which == "batches":
            return self.reply(self.server.packets.status())
        if which == "packet":
            try:
                return self.reply(self.server.packets.ticket(int(args["t"])))
            except (KeyError, ValueError, StopIteration):
                return self.reply({"error": "这批报文未保存在本机"}, 404)
        if which == "record":
            try:
                item = desk.log.details(symbol, int(args["t"]), args.get("raw") == "1")
                return self.reply(item)
            except (KeyError, ValueError):
                return self.reply({"error": "这轮预报未保存到本机"}, 404)
        self.reply({"error": "找不到这项功能"}, 404)

    def do_POST(self):
        if self.url.path not in ("/api/follow", "/api/batch"):
            return self.reply({"error": "找不到这项功能"}, 404)
        port = self.server.server_port
        local = [f"http://{h}:{port}" for h in ("127.0.0.1", "localhost")]
        if (
            self.headers.get("Origin") not in local
            or self.headers.get_content_type() != "application/json"
        ):
            return self.reply({"error": "请在命令行给出的本机页面内启动行情"}, 403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 128:
                raise ValueError("请指定一个市场")
            data = json.loads(self.rfile.read(size))
            if self.url.path == "/api/batch":
                return self.reply(dict(started=self.server.packets.create()))
            symbol = data["asset"]
            self.server.desk.follow(symbol)
            self.reply(dict(focus=symbol))
        except (ValueError, KeyError, TypeError) as e:
            self.reply({"error": str(e)}, 400)


def main():
    p = ArgumentParser(description="打开 QuantLLM 本机工作台")
    p.add_argument("--port", type=int, default=8196)
    p.add_argument("--dir", type=Path, default=CACHE / "workstation", help="本地新记录目录")
    p.add_argument("--asset", choices=BASE, help="启动后主动订阅一个现货市场")
    p.add_argument("--calls", type=int, default=0, help="发出指定份数的有效预测后停止签发")
    p.add_argument("--finish", action="store_true", help="达到指定份数且全部结清后自动退出")
    args = p.parse_args()
    if args.finish and args.calls < 1:
        p.error("--finish 请配合 --calls 设置数量")
    if os.name == "nt":
        import sys

        sys.stdout.reconfigure(errors="replace")
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(ROOT))) as server:
        desk = server.desk = workstation(args.dir.expanduser().resolve(), limit=args.calls)
        packets = server.packets = Batches(args.dir.expanduser().resolve())
        packets.background.start()

        def wait_until_closed():
            while not desk.shutdown.wait(2):
                if desk.issued >= desk.limit and not desk.log.pending():
                    server.shutdown()
                    break

        if args.asset:
            desk.follow(args.asset)
        desk.thread.start()
        if args.finish:
            Thread(target=wait_until_closed, daemon=True).start()
        print(f"QuantLLM  http://127.0.0.1:{server.server_port}/#live", flush=True)
        print(f"新预报存放在 {desk.log.path}，按 Ctrl+C 结束。", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            packets.stop.set()
            desk.stop()
            desk.thread.join(timeout=5)


if __name__ == "__main__":
    main()
