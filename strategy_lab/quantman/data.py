"""Data for the Quantman replica: cached NIFTY 1-min spot, daily OHLC, INDIA VIX, weekly option panels.

All data is read from the local cache (parquet). Dhan is called only for what is missing:
  * spot / daily: strategy_lab.run_fetch already maintains NIFTY_1min / NIFTY_daily (Dhan intraday + daily charts).
  * options:      /charts/rollingoption (expired options, strikes relative to ATM), 1 window <= 2 calendar days,
                  ATM-10..ATM+10, cached per window in raw/options/NIFTY/WEEK{code}/{window_start}.parquet.
  * VIX 1-min:    fetched here once (intraday charts, IDX_I id 21) and cached as raw/INDIAVIX_1min.parquet.
Anything missing is appended to data_gaps.csv by the caller (see Gaps).
"""
import subprocess
import time
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd

from strategy_lab.config import ROOT
from strategy_lab.data.expiry import SPECIAL_SESSIONS, expiry_calendar


def _main_checkout() -> Path:
    """Repo root of the main checkout (raw data and reports are git-ignored and live there)."""
    try:
        common = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        return (ROOT / common).resolve().parent
    except Exception:
        return ROOT


def raw_dir(cfg: dict) -> Path:
    if cfg["data"]["raw_dir"]:
        return Path(cfg["data"]["raw_dir"])
    local = ROOT / "strategy_lab" / "data" / "raw"
    return local if (local / "NIFTY_1min.parquet").exists() else _main_checkout() / "strategy_lab" / "data" / "raw"


def reports_dir(cfg: dict) -> Path:
    return Path(cfg["data"]["reports_dir"]) if cfg["data"]["reports_dir"] else _main_checkout() / "reports"


class Gaps:
    """Collects data gaps; written to data_gaps.csv (never silently skipped)."""

    def __init__(self):
        self.rows: list[dict] = []

    def add(self, day, what: str, detail: str = "") -> None:
        self.rows.append({"date": pd.Timestamp(day).date(), "what": what, "detail": detail})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["date", "what", "detail"]).drop_duplicates()


# ---------------------------------------------------------------- spot / daily / VIX
def sessions(cfg: dict) -> pd.DatetimeIndex:
    """Exchange trading sessions = dates in Dhan's daily NIFTY data (drops mock-trading Saturdays)."""
    d = pd.read_parquet(raw_dir(cfg) / f"{cfg['data']['spot_symbol']}_daily.parquet")
    return pd.DatetimeIndex(d.index.normalize().unique()).sort_values()


def daily_ohlc(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(raw_dir(cfg) / f"{cfg['data']['spot_symbol']}_daily.parquet")[["open", "high", "low", "close"]]


def spot_1min(cfg: dict) -> pd.DataFrame:
    """NIFTY 1-min bars of real sessions only; regular sessions clipped to 09:15-15:29."""
    s = pd.read_parquet(raw_dir(cfg) / f"{cfg['data']['spot_symbol']}_1min.parquet")[["open", "high", "low", "close"]]
    days = sessions(cfg)
    s = s[s.index.normalize().isin(days)]
    tod = s.index.strftime("%H:%M")
    special = s.index.normalize().isin(pd.to_datetime(sorted(SPECIAL_SESSIONS)))
    regular = (tod >= cfg["data"]["session_open"]) & (tod <= cfg["data"]["session_close"])
    return s[regular | special]


def vix_1min(cfg: dict, start: str = "2020-12-01", span_days: int = 85) -> pd.DataFrame:
    """INDIA VIX 1-min, fetched once from Dhan and cached; returns an empty frame if unavailable."""
    path = raw_dir(cfg) / f"{cfg['data']['vix_symbol']}_1min.parquet"
    if path.exists():
        return pd.read_parquet(path)
    try:
        from strategy_lab.data.dhan_client import check_response, get_client
        from strategy_lab.data.fetch import _to_minute_frame
        dhan, parts, s = get_client(), [], pd.Timestamp(start).date()
        while s <= date.today():
            e = min(s + timedelta(days=span_days), date.today())
            r = dhan.intraday_minute_data("21", "IDX_I", "INDEX", s.isoformat(), (e + timedelta(days=1)).isoformat(), 1)
            parts.append(_to_minute_frame(check_response(r)))
            time.sleep(0.3)
            s = e + timedelta(days=1)
        out = pd.concat([p for p in parts if not p.empty]).sort_index()
        out = out[~out.index.duplicated(keep="last")]
        out.to_parquet(path)
        return out
    except Exception as e:  # diagnostic feature only
        print(f"VIX 1-min unavailable ({e}); falling back to daily VIX")
        return pd.DataFrame(columns=["open", "high", "low", "close"])


def vix_daily(cfg: dict) -> pd.DataFrame:
    p = raw_dir(cfg) / f"{cfg['data']['vix_symbol']}_daily.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=["open", "close"])


# ---------------------------------------------------------------- contracts
def expiries(cfg: dict) -> pd.Series:
    """Trading day -> current weekly expiry. Weekday rule with holiday shift taken from the session list;
    checked against the option data (WEEK1 ATM straddle collapses to ~0.1% of spot only on these days)."""
    return expiry_calendar(sessions(cfg), cfg["data"]["spot_symbol"])


def next_expiry(cal: pd.Series, d: pd.Timestamp) -> pd.Timestamp:
    later = cal[cal > cal.loc[d]]
    return later.iloc[0] if len(later) else cal.loc[d] + pd.Timedelta(days=7)


def lot_size(cfg: dict, expiry: pd.Timestamp) -> int:
    lot = None
    for row in cfg["lot_sizes"]:
        if pd.Timestamp(expiry) >= pd.Timestamp(row["from_expiry"]):
            lot = row["lot"]
    return int(lot)


# ---------------------------------------------------------------- option panels
def option_dir(cfg: dict, code: int) -> Path:
    return raw_dir(cfg) / "options" / cfg["data"]["spot_symbol"] / f"WEEK{code}"


@lru_cache(maxsize=4)
def _read_window(path: str) -> pd.DataFrame:
    p = pd.read_parquet(path, columns=["ts", "opt", "strike", "open", "high", "low", "close", "spot"])
    return p.drop_duplicates(["ts", "opt", "strike"]).sort_values(["opt", "strike", "ts"])


def option_day(cfg: dict, day: pd.Timestamp, code: int = 1) -> pd.DataFrame:
    """All 1-min option bars of one day (both sides, every strike seen in the ATM+-band). Empty if missing."""
    d = option_dir(cfg, code)
    for start in (day, day - pd.Timedelta(days=1)):
        f = d / f"{start.date()}.parquet"
        if f.exists():
            p = _read_window(str(f))
            if p.empty:
                continue
            p = p[p["ts"].dt.normalize() == day]
            if len(p):
                return p
    return pd.DataFrame(columns=["ts", "opt", "strike", "open", "high", "low", "close", "spot"])


def download_expiry_day_next_week(cfg: dict, days: list[pd.Timestamp]) -> None:
    """For expiry_day_rule=roll: fetch WEEK2 (next weekly contract) for the given expiry days only."""
    from strategy_lab.data.dhan_client import get_client
    from strategy_lab.data.options_fetch import RateLimiter, fetch_one, offsets
    spec = {"security_id": "13", "exchange_segment": "NSE_FNO", "instrument": "OPTIDX"}
    out = option_dir(cfg, 2)
    out.mkdir(parents=True, exist_ok=True)
    todo = [d for d in days if not (out / f"{d.date()}.parquet").exists()]
    dhan, lim = get_client(), RateLimiter(3.0)
    print(f"WEEK2 expiry-day download: {len(todo)} days", flush=True)
    for k, d in enumerate(todo):
        parts = []
        for opt in ("CALL", "PUT"):
            for off in offsets(cfg["data"]["option_band"]):
                df = fetch_one(dhan, lim, spec, "WEEK", 2, off, opt, d.date(), d.date())
                if df is not None and not df.empty:
                    parts.append(df)
        panel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["ts"])
        panel.to_parquet(out / f"{d.date()}.parquet")
        if k % 10 == 0:
            print(f"  {k + 1}/{len(todo)} {d.date()} rows={len(panel)}", flush=True)
