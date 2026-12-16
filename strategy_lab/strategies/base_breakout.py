"""Reversal candle -> base -> breakout scanner (Strategy #1's setup, any timeframe).

For a bullish reversal candle at bar i (see indicators/candles.py):
  - optional decline rule: low[i] <= the lowest low of the `decline_lookback` bars before it
  - base: the bars after i; any low below low[i] cancels this candidate
  - signal at the first bar j >= i + base_min_bars + 1 whose close is above the base high,
    base high = max(high[i .. j-1])
Several candidates can be live at once; a signal clears all of them (scanning restarts).
Uses each bar's own close only, so a signal is known when bar j closes.
"""
import numpy as np
import pandas as pd

from strategy_lab.indicators.candles import bullish_reversal


def scan(df: pd.DataFrame, base_min_bars: int = 5, decline_lookback: int = 0) -> pd.DataFrame:
    """df: OHLC with a positional order. Returns one row per signal (positions are iloc)."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    pat = bullish_reversal(df).to_numpy()
    n = len(df)
    if decline_lookback > 0:
        prior_min = pd.Series(l).shift(1).rolling(decline_lookback, min_periods=decline_lookback).min().to_numpy()
        with np.errstate(invalid="ignore"):
            declined = l <= prior_min
    else:
        declined = np.ones(n, dtype=bool)

    cands: list[list] = []  # [rev_i, rev_low, base_high_so_far]
    rows = []
    for j in range(n):
        hit = None
        keep = []
        for cd in cands:
            i, rlow, bhigh = cd
            if l[j] < rlow:
                continue                                  # base broken
            if j >= i + base_min_bars + 1 and c[j] > bhigh and hit is None:
                hit = (i, rlow, bhigh)
            cd[2] = max(bhigh, h[j])
            keep.append(cd)
        if hit is not None:
            i, rlow, bhigh = hit
            rows.append({"rev_i": i, "sig_i": j, "pattern": pat[i], "rev_low": rlow,
                         "base_high": bhigh, "sig_close": c[j]})
            cands = []
            continue
        cands = keep
        if pat[j] and declined[j]:
            cands.append([j, l[j], h[j]])
    return pd.DataFrame(rows, columns=["rev_i", "sig_i", "pattern", "rev_low", "base_high", "sig_close"])
