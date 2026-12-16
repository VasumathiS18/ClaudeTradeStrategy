"""Download Dhan rolling expired-options data as a per-window panel.

Each window (1 or 2 consecutive calendar days, the API maximum) is fetched for every
strike offset ATM-N..ATM+N and both CALL/PUT, then written as one parquet file:
    data/raw/options/{SYMBOL}/{EXPIRY_FLAG}{code}/{window_start}.parquet
Rerunning skips windows already on disk, so the download is resumable.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from strategy_lab.config import load_settings, root_path
from strategy_lab.data.dhan_client import PLAN_INACTIVE_CODES, DataPlanInactive, get_client

FIELDS = ["open", "high", "low", "close", "iv", "volume", "oi", "strike", "spot"]
ENDPOINT = "/charts/rollingoption"


class RateLimiter:
    def __init__(self, per_sec: float):
        self.gap, self.lock, self.next = 1.0 / per_sec, threading.Lock(), 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        if t > now:
            time.sleep(t - now)


def windows(trading_days: list[date]) -> list[tuple[date, date]]:
    """Pair consecutive calendar days into one request; otherwise single-day windows."""
    out, i = [], 0
    while i < len(trading_days):
        d = trading_days[i]
        if i + 1 < len(trading_days) and trading_days[i + 1] == d + timedelta(days=1):
            out.append((d, trading_days[i + 1]))
            i += 2
        else:
            out.append((d, d))
            i += 1
    return out


def offsets(n: int) -> list[str]:
    return [f"ATM-{k}" for k in range(n, 0, -1)] + ["ATM"] + [f"ATM+{k}" for k in range(1, n + 1)]


def _parse(side: dict, opt: str, off: str) -> pd.DataFrame:
    df = pd.DataFrame({k: side.get(k) for k in FIELDS + ["timestamp"] if side.get(k) is not None})
    ts = pd.to_datetime(df.pop("timestamp").astype("int64"), unit="s", utc=True)
    df.insert(0, "ts", ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None))
    df.insert(1, "opt", "CE" if opt == "CALL" else "PE")
    df.insert(2, "offset", 0 if off == "ATM" else int(off[3:]))
    return df


def fetch_one(dhan, limiter: RateLimiter, spec: dict, flag: str, code: int, off: str, opt: str,
              start: date, end: date, retries: int = 5) -> pd.DataFrame | None:
    payload = {"securityId": spec["security_id"], "exchangeSegment": spec["exchange_segment"],
               "instrument": spec["instrument"], "expiryFlag": flag, "expiryCode": code, "strike": off,
               "drvOptionType": opt, "requiredData": FIELDS, "fromDate": start.isoformat(),
               "toDate": end.isoformat(), "interval": "1"}
    for attempt in range(retries):
        limiter.wait()
        try:
            r = dhan.dhan_http.post(ENDPOINT, payload)
        except Exception as e:  # network hiccup
            err = str(e)
        else:
            if r.get("status") == "success":
                inner = (r.get("data") or {}).get("data") or {}
                side = inner.get("ce") if opt == "CALL" else inner.get("pe")
                if not side or not side.get("timestamp"):
                    return pd.DataFrame()
                return _parse(side, opt, off)
            err = str(r.get("remarks")) + str(r.get("data"))
            if any(c in err for c in PLAN_INACTIVE_CODES):
                raise DataPlanInactive("Data API plan inactive — check dataPlan in Dhan profile.")
            if "DH-907" in err:
                return pd.DataFrame()
        time.sleep(2 ** attempt)  # rate-limit / transient error back-off
    print(f"  giving up {start} {opt} {off}: {err[:120]}", flush=True)
    return None


def download(symbol: str, start: str, end: str | None = None, flag: str = "WEEK", code: int = 1,
             n_strikes: int = 10, workers: int = 4, req_per_sec: float = 3.0) -> Path:
    settings = load_settings()
    spec = settings["options"]["underlyings"][symbol]
    out_dir = root_path(settings["paths"]["raw_dir"]) / "options" / symbol / f"{flag}{code}"
    out_dir.mkdir(parents=True, exist_ok=True)

    daily = pd.read_parquet(root_path(settings["paths"]["raw_dir"]) / f"{symbol}_daily.parquet")
    days = [d.date() for d in daily.loc[start:end].index]
    todo = [w for w in windows(days) if not (out_dir / f"{w[0]}.parquet").exists()]
    series = [(o, t) for t in ("CALL", "PUT") for o in offsets(n_strikes)]
    print(f"{symbol} {flag}{code}: {len(days)} trading days, {len(todo)} windows to fetch "
          f"x {len(series)} series = {len(todo) * len(series)} requests", flush=True)

    limiter, local = RateLimiter(req_per_sec), threading.local()

    def job(w):
        if not hasattr(local, "dhan"):
            local.dhan = get_client()
        parts = []
        for off, opt in series:
            df = fetch_one(local.dhan, limiter, spec, flag, code, off, opt, *w)
            if df is None:
                return w, False, 0
            if not df.empty:
                parts.append(df)
        panel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["ts"])
        tmp = out_dir / f"{w[0]}.parquet.tmp"
        panel.to_parquet(tmp)
        tmp.replace(out_dir / f"{w[0]}.parquet")
        return w, True, len(panel)

    t0, done, failed = time.time(), 0, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(job, w) for w in todo]
        for f in as_completed(futs):
            w, ok, rows = f.result()
            done += 1
            if not ok:
                failed.append(w)
            if done % 10 == 0 or done == len(todo):
                el = time.time() - t0
                eta = el / done * (len(todo) - done)
                print(f"  {done}/{len(todo)} windows  last={w[0]} rows={rows}  "
                      f"elapsed {el / 60:.1f}m  eta {eta / 60:.1f}m", flush=True)
    print(f"Finished. {len(failed)} windows failed (rerun to retry): {failed[:10]}", flush=True)
    return out_dir


def load_panel(symbol: str, start: str | None = None, end: str | None = None,
               flag: str = "WEEK", code: int = 1) -> pd.DataFrame:
    settings = load_settings()
    d = root_path(settings["paths"]["raw_dir"]) / "options" / symbol / f"{flag}{code}"
    files = sorted(p for p in d.glob("*.parquet")
                   if (start is None or p.stem >= start) and (end is None or p.stem <= end))
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True) if files else pd.DataFrame()
