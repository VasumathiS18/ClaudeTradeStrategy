"""Fetch, probe and cache daily OHLC from Dhan."""
import json
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from dhanhq import dhanhq

from strategy_lab.config import load_settings, root_path
from strategy_lab.data.dhan_client import check_response, get_client

COLS = ["open", "high", "low", "close", "volume"]


def _raw_dir() -> Path:
    d = root_path(load_settings()["paths"]["raw_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def _to_frame(data: dict | None) -> pd.DataFrame:
    if not data or not data.get("timestamp"):
        return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], name="date"))
    ts = pd.to_datetime(pd.Series(data["timestamp"], dtype="float64"), unit="s", utc=True)
    idx = pd.DatetimeIndex(ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize(), name="date")
    df = pd.DataFrame({c: data.get(c, [0] * len(idx)) for c in COLS}, index=idx).astype(float)
    return df[~df.index.duplicated(keep="last")].sort_index()


def _clean(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    bad = (df[["open", "high", "low", "close"]] <= 0).any(axis=1) | (df["high"] < df["low"])
    return df[~bad], int(bad.sum())


def fetch_range(dhan: dhanhq, spec: dict, start: date, end: date) -> pd.DataFrame:
    resp = dhan.historical_daily_data(
        security_id=spec["security_id"],
        exchange_segment=spec["exchange_segment"],
        instrument_type=spec["instrument_type"],
        from_date=start.isoformat(),
        to_date=(end + timedelta(days=1)).isoformat(),  # Dhan's to_date is exclusive
    )
    return _to_frame(check_response(resp))


def probe_history(dhan: dhanhq, spec: dict, today: date | None = None) -> pd.DataFrame:
    """Fetch yearly chunks backwards until `probe_empty_years_to_stop` consecutive empty years."""
    cfg = load_settings()["fetch"]
    today = today or date.today()
    chunks, empty_run, end = [], 0, today
    while end.year >= cfg["probe_floor_year"]:
        start = date(end.year, 1, 1)
        df = fetch_range(dhan, spec, start, end)
        time.sleep(cfg["request_sleep_sec"])
        if df.empty:
            empty_run += 1
            if empty_run >= cfg["probe_empty_years_to_stop"]:
                break
        else:
            empty_run = 0
            chunks.append(df)
        end = start - timedelta(days=1)
    if not chunks:
        return _to_frame(None)
    out = pd.concat(chunks).sort_index()
    return out[~out.index.duplicated(keep="last")]


def load_daily(symbol: str, spec: dict | None = None, refresh: bool = True, dhan: dhanhq | None = None) -> pd.DataFrame:
    """Return cached daily bars, fetching full history once and only missing dates afterwards."""
    spec = spec or load_settings()["symbols"][symbol]
    path = _raw_dir() / f"{symbol}_daily.parquet"
    cached = pd.read_parquet(path) if path.exists() else None
    if cached is not None and not refresh:
        return cached

    dhan = dhan or get_client()
    if cached is None or cached.empty:
        new = probe_history(dhan, spec)
        merged = new
    else:
        # re-fetch from the last cached date (inclusive) so a provisional last bar is replaced
        last = cached.index.max().date()
        new = fetch_range(dhan, spec, last, date.today()) if last < date.today() else cached.iloc[0:0]
        merged = pd.concat([cached, new])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()

    merged, n_bad = _clean(merged)
    merged.to_parquet(path)
    _write_meta(symbol, merged, n_bad)
    return merged


def _write_meta(symbol: str, df: pd.DataFrame, n_bad: int) -> None:
    path = _raw_dir() / "meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    meta[symbol] = {
        "earliest": str(df.index.min().date()) if len(df) else None,
        "latest": str(df.index.max().date()) if len(df) else None,
        "bars": len(df),
        "dropped_bad_bars": n_bad,
        "updated": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(meta, indent=2))


def security_master(refresh: bool = False) -> pd.DataFrame:
    """Dhan compact security master, cached as CSV."""
    path = _raw_dir() / "security_master.csv"
    if refresh or not path.exists():
        df = dhanhq.fetch_security_list("compact", filename=str(path))
    else:
        df = pd.read_csv(path, low_memory=False)
    return df


def find_indices(master: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Rows of IDX_I-style index instruments whose trading symbol matches any of `names`."""
    inst = master["SEM_INSTRUMENT_NAME"].astype(str).str.upper()
    sym = master["SEM_TRADING_SYMBOL"].astype(str).str.upper()
    mask = (inst == "INDEX") & sym.isin([n.upper() for n in names])
    cols = [c for c in ["SEM_EXM_EXCH_ID", "SEM_SEGMENT", "SEM_SMST_SECURITY_ID", "SEM_TRADING_SYMBOL",
                        "SM_SYMBOL_NAME", "SEM_CUSTOM_SYMBOL", "SEM_INSTRUMENT_NAME"] if c in master]
    return master.loc[mask, cols]


def _to_minute_frame(data: dict | None) -> pd.DataFrame:
    if not data or not data.get("timestamp"):
        return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], name="ts"))
    ts = pd.to_datetime(pd.Series(data["timestamp"], dtype="float64"), unit="s", utc=True)
    idx = pd.DatetimeIndex(ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None), name="ts")
    df = pd.DataFrame({c: data.get(c, [0] * len(idx)) for c in COLS}, index=idx).astype(float)
    return df[~df.index.duplicated(keep="last")].sort_index()


def load_intraday(symbol: str, start: str = "2020-10-01", interval: int = 1, refresh: bool = True,
                  dhan: dhanhq | None = None, span_days: int = 85) -> pd.DataFrame:
    """1-min (or `interval`-min) spot OHLC, cached at raw/{symbol}_{interval}min.parquet.

    Bars are labelled by their start minute (09:15 = first bar). Only dates after the cached
    end are fetched on refresh. Dhan serves index minute data from ~2017, <= 90 days a call.
    """
    spec = load_settings()["symbols"][symbol]
    path = _raw_dir() / f"{symbol}_{interval}min.parquet"
    cached = pd.read_parquet(path) if path.exists() else None
    if cached is not None and not refresh:
        return cached
    dhan = dhan or get_client()
    begin = pd.Timestamp(start).date() if cached is None or cached.empty else (cached.index.max() + pd.Timedelta(days=1)).date()
    end_all = date.today()
    parts = [] if cached is None else [cached]
    s = begin
    while s <= end_all:
        e = min(s + timedelta(days=span_days), end_all)
        resp = dhan.intraday_minute_data(spec["security_id"], spec["exchange_segment"], spec["instrument_type"],
                                         s.isoformat(), (e + timedelta(days=1)).isoformat(), interval)
        parts.append(_to_minute_frame(check_response(resp)))
        time.sleep(load_settings()["fetch"]["request_sleep_sec"])
        s = e + timedelta(days=1)
    out = pd.concat([p for p in parts if not p.empty]).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out.to_parquet(path)
    return out
