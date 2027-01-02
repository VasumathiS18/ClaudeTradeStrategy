"""Local server behind the page: runs the backtest with the settings you pick.

    python -m strategy_lab.momentum500.serve     then use http://127.0.0.1:8936 (opens by itself); Ctrl+C stops it

Only this computer can reach it. It reads saved prices, downloads new ones from NSE only when "Update prices" is pressed, asks Dhan for company figures
when "Start today" or "My portfolios" is opened, and never places orders. Portfolios are saved in my_portfolios.json in the data folder.
"""
import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from strategy_lab.momentum500 import check_params, load_config
from strategy_lab.momentum500.data import load
from strategy_lab.momentum500.outside import directory
from strategy_lab.momentum500.portfolios import Refused, answer
from strategy_lab.momentum500.report import boot, csv_text, page, run_payload, stock_payload
from strategy_lab.momentum500.scores import company_scores
from strategy_lab.momentum500.update import update

HERE = Path(__file__).parent
VERSION = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(HERE.iterdir()) if p.suffix in (".py", ".html", ".yaml"))).hexdigest()


def same_version(url: str) -> bool:
    """Does the copy that already holds the port run this code?"""
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"{url}/version", timeout=5) as r:
            return r.read().decode() == VERSION
    except OSError:
        return False


class Handler(BaseHTTPRequestHandler):
    cfg: dict
    got = None                                             # data.Loaded
    lock = threading.Lock()
    job = {"running": False, "text": "", "lines": [], "error": None, "last": None}                                # the newest price update

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, "Forbidden", "text/plain")
        if self.path == "/version":
            return self.reply(200, VERSION, "text/plain")
        if self.path != "/":
            return self.reply(404, "Not found", "text/plain")
        g = self.got
        self.reply(200, page(boot(self.cfg, g.market, g.first, g.folder)), "text/html; charset=utf-8")

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not self.allowed() or self.headers.get_content_type() != "application/json" or size > (15_000_000 if self.path == "/api/portfolios" else 20000):
            return self.reply(400, {"error": "Bad request"})
        if self.path == "/api/update":
            return self.reply(200, self.start_update())
        if self.path == "/api/update/status":
            return self.reply(200, self.job)
        if self.path == "/api/quality":
            try:
                known = set(self.got.market.symbols) | set(directory(self.got)["isins"])
                want = [s for s in json.loads(self.rfile.read(size))["stocks"] if s in known][:60]
            except (KeyError, ValueError, TypeError):
                return self.reply(400, {"error": "Bad request"})
            return self.reply(200, company_scores(self.cfg, self.got.folder, want))
        try:
            ask, g = json.loads(self.rfile.read(size)), self.got
            p, bad = check_params(self.cfg, ask["params"])
            if not bad and p["from"] < g.first:
                bad["from"] = f"Prices and index lists allow {g.first} or later"
            if not bad and p["from"] > str(g.market.dates[-1].date()):
                bad["from"] = f"Prices end on {g.market.dates[-1].date()}"
            if bad:
                return self.reply(422, {"fields": bad})
            with self.lock:
                if self.path == "/api/run":
                    t0, out = time.time(), run_payload(g.market, p, self.cfg["charges"], g.notes)
                    print(f"{p['from']} to {p['to']}: {out['summary']['strategy']['cagr']:+.1%} a year, {len(out['trades'])} trades ({time.time() - t0:.1f}s)", flush=True)
                    return self.reply(200, out)
                if self.path == "/api/portfolios":
                    return self.reply(200, answer(g, ask, p, self.cfg))
                if self.path == "/api/stock":
                    return self.reply(200, stock_payload(g.market, p, ask["s"], ask["in"], ask["out"]))
                if self.path == "/api/csv":
                    return self.reply(200, csv_text(run_payload(g.market, p, self.cfg["charges"])), "text/csv; charset=utf-8")
            self.reply(404, {"error": "Not found"})
        except ConnectionError:                            # the browser closed the page or reloaded: nobody to answer
            raise
        except Refused as e:
            self.reply(422, {"error": str(e)})
        except (KeyError, ValueError, TypeError) as e:
            self.reply(400, {"error": f"{type(e).__name__}: {e}"})
        except Exception as e:                             # keep serving, and show the reason in the page
            self.reply(500, {"error": f"{type(e).__name__}: {e}"})
            raise

    @classmethod
    def start_update(cls) -> dict:
        """Download in the background; the page asks for the status. Runs keep using the old prices until the new ones are loaded."""
        with cls.lock:
            if not cls.job["running"]:
                cls.job = {"running": True, "text": "Starting…", "lines": [], "error": None, "last": None}
                threading.Thread(target=cls.run_update, daemon=True).start()
            return cls.job

    @classmethod
    def run_update(cls) -> None:
        def say(text):
            print(text, flush=True)
            cls.job = {**cls.job, "text": str(text)}
        try:
            got, lines = update(cls.cfg, say)
            with cls.lock:
                cls.got = got
            cls.job = {"running": False, "text": "", "lines": lines, "error": None, "last": str(got.market.dates[-1].date())}
        except Exception as e:                             # show the reason in the page and keep the old prices
            print(f"Price update failed: {type(e).__name__}: {e}", flush=True)
            cls.job = {"running": False, "text": "", "lines": [], "error": str(e) or type(e).__name__, "last": None}

    def allowed(self) -> bool:
        """Refuse other sites that point a host name at this computer."""
        return self.headers.get("Host", "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")

    def reply(self, status: int, body, kind: str = "application/json") -> None:
        data = (body if isinstance(body, str) else json.dumps(body, separators=(",", ":"), allow_nan=False)).encode()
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

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):                  # a dropped browser connection is normal, not an error to show
            super().handle_error(request, client_address)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8936)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    Handler.cfg = load_config()
    try:
        server = Server(("127.0.0.1", a.port), Handler)
    except OSError:
        if not same_version(url):
            sys.exit(f"An older copy of this tool (or another program) is still using {url}.\n"
                     "Close its black window, then open start_momentum.cmd again.")
        print(f"The page is already running: {url}")
        if not a.no_browser:
            webbrowser.open(url)
        return
    print("Reading prices…", flush=True)
    Handler.got = load(Handler.cfg)
    print(f"Page: {url}   (keep this window open; Ctrl+C stops it)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
