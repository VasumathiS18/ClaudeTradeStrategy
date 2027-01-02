"""Local server behind the report page: reads the parquet files for the dates you pick, runs the backtest, sends back the trades.

    python -m strategy_lab.box935.serve          then use http://127.0.0.1:8935 (opens by itself); Ctrl+C stops it

Only this computer can reach it. Updated parquet files are picked up on the next run, no restart needed.
"""
import argparse
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from strategy_lab.box935 import check_params, load_config
from strategy_lab.box935.data import Market, load
from strategy_lab.box935.report import GUIDE, boot, csv_text, day_payload, page, run_payload
from strategy_lab.quantman import data as D


class Store:
    """The market data, loaded once and again whenever the files on disk change."""

    def __init__(self, cfg: dict):
        self.cfg, self.lock, self.stamp, self.data = cfg, threading.Lock(), None, None

    def market(self) -> Market:
        raw, sym = D.raw_dir(self.cfg), self.cfg["data"]["spot_symbol"]
        files = [raw / f"{sym}_1min.parquet", raw / f"{sym}_daily.parquet", *(raw / "options_merged").glob(f"{sym}_*.parquet")]
        stamp = {f.name: f.stat().st_mtime_ns for f in files}
        with self.lock:
            if stamp != self.stamp:
                self.data, self.stamp = load(self.cfg), stamp
            return self.data

    def warm(self) -> None:
        """Read the option files in the background, newest year first, so the first run over a long period is quick."""
        m = self.market()
        for year in sorted({d[:4] for d in m.dates}, reverse=True):
            m.options(next(i for i, d in enumerate(m.dates) if d[:4] == year))


class Handler(BaseHTTPRequestHandler):
    store: Store
    cfg: dict

    def do_GET(self):
        if self.allowed() and self.path == "/":
            self.reply(200, page(boot(self.cfg, self.store.market())), "text/html; charset=utf-8")
        elif self.allowed() and self.path == "/guide":
            self.reply(200, GUIDE.read_text(encoding="utf-8"), "text/html; charset=utf-8")
        elif self.allowed():
            self.reply(404, "Not found", "text/plain")

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not self.allowed() or self.path not in ("/api/run", "/api/day", "/api/csv") or self.headers.get_content_type() != "application/json" or size > 20000:
            return self.reply(400, {"error": "Bad request"})
        try:
            ask = json.loads(self.rfile.read(size))
            p, bad = check_params(self.cfg, ask["params"])
            if bad:
                return self.reply(422, {"fields": bad})
            m, t0 = self.store.market(), time.time()
            if self.path == "/api/run":
                out = {**run_payload(m, p), "last": m.dates[-1]}
                print(f"{p['from']} to {p['to']}: {len(out['trades'])} trades, net Rs {sum(t['net'] for t in out['trades']):,.0f} "
                      f"({time.time() - t0:.1f}s)", flush=True)
            elif self.path == "/api/day":
                out = day_payload(m, p, ask["d"])
            else:
                return self.reply(200, csv_text(run_payload(m, p)), "text/csv; charset=utf-8")
            self.reply(200, out)
        except (KeyError, ValueError, TypeError) as e:
            self.reply(400, {"error": f"{type(e).__name__}: {e}"})
        except Exception as e:                             # keep serving, and show the reason in the page
            self.reply(500, {"error": f"{type(e).__name__}: {e}"})
            raise

    def allowed(self) -> bool:
        """Refuse other sites that point a host name at this computer."""
        ok = self.headers.get("Host", "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")
        if not ok and self.command == "GET":
            self.reply(403, "Forbidden", "text/plain")
        return ok

    def reply(self, status: int, body, kind: str = "application/json") -> None:
        data = (body if isinstance(body, str) else json.dumps(body, separators=(",", ":"))).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = False                            # on Windows a second copy would otherwise share the port silently
    daemon_threads = True


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8935)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    Handler.cfg = load_config()
    Handler.store = Store(Handler.cfg)
    try:
        server = Server(("127.0.0.1", a.port), Handler)
    except OSError:
        print(f"Port {a.port} is in use, so the report is probably already running: {url}")
        if not a.no_browser:
            webbrowser.open(url)
        return
    print(f"Reading {D.raw_dir(Handler.cfg)}", flush=True)
    threading.Thread(target=Handler.store.warm, daemon=True).start()
    print(f"Report: {url}   (keep this window open; Ctrl+C stops it)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
