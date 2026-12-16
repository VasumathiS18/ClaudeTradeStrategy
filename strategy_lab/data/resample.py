"""Daily -> weekly (W-FRI) / monthly (month-end) bars.

Each output bar has `last_date` (last trading day inside the period) and `complete`.
Higher-timeframe values must only be joined to daily dates strictly after `last_date`
of a complete bar — see `align_to_daily`.
"""
import pandas as pd

RULES = {"W": "W-FRI", "M": "ME"}


def resample(daily: pd.DataFrame, tf: str) -> pd.DataFrame:
    """daily: index = DatetimeIndex (dates), columns open/high/low/close[/volume]."""
    rule = RULES[tf]
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in daily:
        agg["volume"] = "sum"
    g = daily.resample(rule)
    out = g.agg(agg)
    out["last_date"] = daily.index.to_series().resample(rule).max()
    out["first_date"] = daily.index.to_series().resample(rule).min()
    out = out.dropna(subset=["close"])
    last_daily = daily.index.max()
    # complete if a later daily bar exists, or the calendar period has already ended
    out["complete"] = (out["last_date"] < last_daily) | (out.index <= last_daily)
    out.index.name = "period_end"
    return out


def align_to_daily(daily_index: pd.DatetimeIndex, htf: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Join complete higher-timeframe columns onto daily dates with no look-ahead.

    A value from a period becomes visible on the first daily bar AFTER that period's last_date.
    """
    src = htf.loc[htf["complete"], cols + ["last_date"]].copy()
    src = src.set_index("last_date").sort_index()
    # shift availability: visible from the next daily bar after last_date
    pos = daily_index.searchsorted(src.index, side="right")
    src = src[pos < len(daily_index)]
    src.index = daily_index[pos[pos < len(daily_index)]]
    src = src[~src.index.duplicated(keep="last")]
    return src.reindex(daily_index).ffill()
