"""Strategy #1 — MTF trend pullback / base breakout: the daily-timeframe pieces.

gate(daily, p)    True at day t's close when
                    monthly: the latest *confirmed* monthly fractal pivot high (pivot_left /
                             pivot_right months each side; confirmed once the right-side months
                             have closed) was the all-time high when it formed, and the close is
                             within max_dd_from_ath of it
                    weekly:  RSI(rsi_len) <= rsi_oversold in any of the last
                             oversold_lookback_weeks completed weeks
signals(daily, p) daily bullish reversal candle, >= base_min_bars candles with no new low,
                  first close above the base high, with the gate True on the signal day.
                  No decline rule before the reversal candle (the brief has none on the daily
                  chart; the weekly RSI condition plays that role).
Higher-timeframe values become visible on the first daily bar after their period ends.
"""
import pandas as pd

from strategy_lab.data.resample import align_to_daily, resample
from strategy_lab.indicators.core import rsi
from strategy_lab.strategies.base_breakout import scan


def monthly_ath_pivot(daily: pd.DataFrame, left: int = 2, right: int = 2) -> pd.Series:
    """Daily series: high of the latest confirmed monthly pivot high that was an ATH (else NaN)."""
    m = resample(daily, "M")
    m = m[m["complete"]].copy()
    hi = m["high"]
    win = hi.rolling(left + right + 1, center=True).max()
    is_pivot = (hi == win) & (hi.shift(-right).notna())
    was_ath = hi >= hi.cummax()               # highest monthly high in the data up to that month
    piv = m.loc[is_pivot & was_ath, ["high"]].copy()
    # confirmed when the `right`-th later month closes -> visible after that month's last_date
    conf = m["last_date"].shift(-right).reindex(piv.index)
    piv["last_date"], piv["complete"] = conf.values, True
    piv = piv.dropna(subset=["last_date"])
    return align_to_daily(daily.index, piv, ["high"])["high"].rename("pivot_ath")


def weekly_oversold(daily: pd.DataFrame, rsi_len: int = 14, level: float = 40,
                    lookback_weeks: int = 3) -> pd.Series:
    w = resample(daily, "W")
    w = w[w["complete"]].copy()
    w["rsi"] = rsi(w["close"], rsi_len)
    w["oversold"] = (w["rsi"].rolling(lookback_weeks, min_periods=1).min() <= level).astype(float)
    return align_to_daily(daily.index, w, ["oversold"])["oversold"].fillna(0).astype(bool)


def gate(daily: pd.DataFrame, p: dict) -> pd.DataFrame:
    piv = monthly_ath_pivot(daily, p["pivot_left"], p["pivot_right"])
    ws = weekly_oversold(daily, p["rsi_len"], p["rsi_oversold"], p["oversold_lookback_weeks"])
    near = daily["close"] >= piv * (1 - p["max_dd_from_ath"])
    return pd.DataFrame({"pivot_ath": piv, "monthly_ok": near.fillna(False), "weekly_ok": ws,
                         "gate": near.fillna(False) & ws}, index=daily.index)


def signals(daily: pd.DataFrame, p: dict) -> pd.DataFrame:
    g = gate(daily, p)
    s = scan(daily.reset_index(drop=True), base_min_bars=p["base_min_bars"], decline_lookback=0)
    if s.empty:
        return s
    s["rev_date"] = daily.index[s["rev_i"]]
    s["date"] = daily.index[s["sig_i"]]
    s["gate"] = g["gate"].to_numpy()[s["sig_i"]]
    return s[s["gate"]].reset_index(drop=True)
