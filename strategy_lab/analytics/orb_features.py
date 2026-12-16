"""Trend / momentum features of an ORB signal, from NIFTY spot 3-min bars known at the signal close.

All indicators run continuously across sessions on 3-min bars labelled by close time, and are read
at the signal bar itself (its close is the signal). `d` = +1 for a CE (up) signal, -1 for PE, so
"aligned" features are positive when the indicator agrees with the trade direction.

  st_aligned      Supertrend(10, 3) direction agrees with the trade
  st_dist_atr     d x (close - Supertrend line) / ATR(14)
  ma20_aligned    close beyond SMA20 in the trade direction;   ma20_dist_atr likewise in ATRs
  ma50_aligned    close beyond SMA50 in the trade direction;   ma50_dist_atr
  ma_stack        SMA20 beyond SMA50 in the trade direction
  ma20_slope_bps  d x SMA20 change over 3 bars, in bps of price
  rsi_aligned     d x (RSI(14) - 50)
  adx             ADX(14)
  roc5_bps        d x 5-bar return in bps
  bar_body        body / range of the breakout bar, direction-signed (1 = full candle in direction)
  break_atr       d x (close - broken box edge) / ATR(14)   (how far beyond the box it closed)
  box_atr         box height / ATR(14);   box_pct = box height / spot in %
  gap_pct         d x (today's open / previous close - 1) in %
  day_move_bps    d x (close / today's open - 1) in bps
  sig_min         minutes after 09:15 of the signal
"""
import numpy as np
import pandas as pd

from strategy_lab.indicators.core import adx, atr, rsi, sma
from strategy_lab.indicators.trend import supertrend

FEATURES = ["st_aligned", "st_dist_atr", "ma20_aligned", "ma20_dist_atr", "ma50_aligned", "ma50_dist_atr",
            "ma_stack", "ma20_slope_bps", "rsi_aligned", "adx", "roc5_bps", "bar_body", "break_atr",
            "box_atr", "box_pct", "gap_pct", "day_move_bps", "sig_min"]


def bar_indicators(bars3: pd.DataFrame) -> pd.DataFrame:
    f = bars3.copy()
    f = f.join(supertrend(bars3, 10, 3.0))
    f["atr14"] = atr(bars3, 14)
    f["sma20"], f["sma50"] = sma(bars3["close"], 20), sma(bars3["close"], 50)
    f["rsi14"] = rsi(bars3["close"], 14)
    f["adx14"] = adx(bars3, 14)
    f["roc5"] = bars3["close"] / bars3["close"].shift(5) - 1
    day = f.index.normalize()
    f["day_open"] = f["open"].groupby(day).transform("first")
    last_close = f["close"].groupby(day).last()
    f["prev_close"] = pd.Series(day, index=f.index).map(last_close.shift(1))
    return f


def signal_features(sig: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    """sig: rows with t_sig, opt, box_high, box_low. Returns FEATURES aligned to sig's index."""
    b = ind.reindex(sig["t_sig"]).set_axis(sig.index)
    d = np.where(sig["opt"] == "CE", 1.0, -1.0)
    edge = np.where(d > 0, sig["box_high"], sig["box_low"])
    c, a = b["close"], b["atr14"]
    rng = (b["high"] - b["low"]).replace(0, np.nan)
    f = pd.DataFrame(index=sig.index)
    f["st_aligned"] = (b["st_dir"] * d > 0).astype(float).where(b["st_dir"].notna())
    f["st_dist_atr"] = d * (c - b["st_line"]) / a
    f["ma20_aligned"] = (d * (c - b["sma20"]) > 0).astype(float).where(b["sma20"].notna())
    f["ma20_dist_atr"] = d * (c - b["sma20"]) / a
    f["ma50_aligned"] = (d * (c - b["sma50"]) > 0).astype(float).where(b["sma50"].notna())
    f["ma50_dist_atr"] = d * (c - b["sma50"]) / a
    f["ma_stack"] = (d * (b["sma20"] - b["sma50"]) > 0).astype(float).where(b["sma50"].notna())
    sma20_prev = ind["sma20"].shift(3).reindex(sig["t_sig"]).to_numpy()
    f["ma20_slope_bps"] = d * (b["sma20"] - sma20_prev) / c * 1e4
    f["rsi_aligned"] = d * (b["rsi14"] - 50)
    f["adx"] = b["adx14"]
    f["roc5_bps"] = d * b["roc5"] * 1e4
    f["bar_body"] = d * (b["close"] - b["open"]) / rng
    f["break_atr"] = d * (c - edge) / a
    f["box_atr"] = (sig["box_high"] - sig["box_low"]) / a
    f["box_pct"] = (sig["box_high"] - sig["box_low"]) / sig["spot"] * 100
    f["gap_pct"] = d * (b["day_open"] / b["prev_close"] - 1) * 100
    f["day_move_bps"] = d * (c / b["day_open"] - 1) * 1e4
    f["sig_min"] = (sig["t_sig"] - sig["t_sig"].dt.normalize() - pd.Timedelta("09:15:00")).dt.total_seconds() / 60
    return f
