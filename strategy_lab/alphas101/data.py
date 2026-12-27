"""Bars for the alpha study, from the cached Dhan files (strategy_lab/data/raw)."""
from pathlib import Path

import numpy as np
import pandas as pd

OHLC = {"open": "first", "high": "max", "low": "min", "close": "last"}
MINUTES = 375                       # 09:15 .. 15:29


def load_daily(raw: Path, symbol: str) -> pd.DataFrame:
    d = pd.read_parquet(raw / f"{symbol}_daily.parquet").sort_index()
    d["volume"] = d["volume"].where(d["volume"] > 0).ffill()      # 2-3 days have no volume
    return d


def weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Weeks labelled by their last trading day; an unfinished last week is dropped."""
    key = daily.index.to_period("W-FRI")
    w = daily.groupby(key).agg({**OHLC, "volume": "sum"})
    w.index = pd.DatetimeIndex(daily.index.to_series().groupby(key).max().to_numpy(), name="date")
    return w if daily.index[-1].dayofweek >= 4 else w.iloc[:-1]


def option_volume(raw: Path, symbol: str) -> pd.Series | None:
    """Contracts traded per minute in the nearest weekly expiry around the money (CE + PE).

    Stand-in for index futures volume, which Dhan does not keep by the minute for expired contracts.
    """
    path = raw / "volume" / f"{symbol}_opt_1min.parquet"
    if not path.exists():
        return None
    v = pd.read_parquet(path).set_index("ts").sort_index()
    return (v["ce_volume"] + v["pe_volume"]).between_time("09:15", "15:29")


def minutes(raw: Path, symbol: str, daily: pd.DataFrame, min_bars: int = 370) -> pd.DataFrame:
    """Full 375-minute days only. Days absent from the daily file (mock and Saturday sessions) are dropped.

    With option volume on disk, `volume` is added. It is NaN on days that have none.
    """
    m = pd.read_parquet(raw / f"{symbol}_1min.parquet").between_time("09:15", "15:29")
    m = m[~m.index.duplicated()].sort_index()
    day = m.index.normalize()
    n = pd.Series(1, index=m.index).groupby(day).sum()
    days = n.index[(n >= min_bars) & n.index.isin(daily.index)]
    grid = pd.DatetimeIndex((days.to_numpy()[:, None] + (pd.Timedelta("9h15min") + pd.to_timedelta(
        np.arange(MINUTES), unit="min")).to_numpy()).ravel(), name="ts")
    m = m[day.isin(days)].reindex(grid)
    m["close"] = m["close"].groupby(m.index.normalize()).ffill().bfill()
    for k in ("open", "high", "low"):
        m[k] = m[k].fillna(m["close"])
    m = m[list(OHLC)]
    vol = option_volume(raw, symbol)
    if vol is not None:
        vol = vol.reindex(m.index)
        has = vol.notna().groupby(m.index.normalize()).transform("mean") > 0.9
        m["volume"] = vol.fillna(0).where(has)
    return m


def intraday(m: pd.DataFrame, size: int) -> pd.DataFrame:
    """`size`-minute bars labelled by start. Volume only if the minutes carry it."""
    if MINUTES % size:
        raise ValueError(f"{size} does not divide {MINUTES}")
    a = {k: m[k].to_numpy().reshape(-1, size) for k in OHLC}
    out = pd.DataFrame({"open": a["open"][:, 0], "high": a["high"].max(1), "low": a["low"].min(1),
                        "close": a["close"][:, -1]}, index=m.index[::size])
    if "volume" in m:
        out["volume"] = m["volume"].to_numpy().reshape(-1, size).sum(1)
    return out


def load_all(raw: Path, symbol: str, timeframes) -> dict[str, tuple[pd.DataFrame, int]]:
    """{timeframe: (bars, bars per day)}; bars per day is 1 for day and week."""
    daily, out, m = load_daily(raw, symbol), {}, None
    for tf in timeframes:
        if tf == "day":
            out[tf] = (daily, 1)
        elif tf == "week":
            out[tf] = (weekly(daily), 1)
        else:
            m = minutes(raw, symbol, daily) if m is None else m
            size = int(tf.rstrip("m"))
            out[tf] = (intraday(m, size), MINUTES // size)
    return out
