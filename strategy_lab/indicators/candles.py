"""Objective bullish reversal candle definitions (shared by the daily and 3-minute charts).

All rules use only the candle itself and the one before it (no look-ahead).

  range = high - low, body = |close - open|
  lower wick = min(open, close) - low, upper wick = high - max(open, close)

  hammer     lower wick >= 2 x body, lower wick >= 50% of range, upper wick <= 25% of range
  pin bar    lower wick >= 66% of range (the "nose" points down; body colour does not matter)
  engulfing  previous candle red, this candle green, opens <= previous close,
             closes >= previous open, and its body is larger than the previous body
  harami     previous candle red with body >= 50% of its range; this candle green with its
             body inside the previous body (open >= prev close, close <= prev open), smaller body

A candle with zero range is never a pattern. When several match, the first in the order
engulfing, hammer, pin bar, harami is reported.
"""
import numpy as np
import pandas as pd

PATTERNS = ("engulfing", "hammer", "pin_bar", "harami")


def bullish_reversal(df: pd.DataFrame) -> pd.Series:
    """Name of the bullish reversal pattern on each bar, or '' if none."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    rng = h - l
    body = np.abs(c - o)
    lower = np.minimum(o, c) - l
    upper = h - np.maximum(o, c)
    po, pc = np.roll(o, 1), np.roll(c, 1)
    prng = np.roll(rng, 1)
    pbody = np.abs(pc - po)
    has_prev = np.arange(len(df)) > 0
    ok = rng > 0

    with np.errstate(invalid="ignore", divide="ignore"):
        hammer = ok & (lower >= 2 * body) & (lower >= 0.5 * rng) & (upper <= 0.25 * rng)
        pin = ok & (lower >= 0.66 * rng)
        prev_red = has_prev & (pc < po)
        green = c > o
        engulf = ok & prev_red & green & (o <= pc) & (c >= po) & (body > pbody)
        harami = ok & prev_red & (pbody >= 0.5 * prng) & green & (o >= pc) & (c <= po) & (body < pbody)

    out = np.full(len(df), "", dtype=object)
    for name, mask in (("harami", harami), ("pin_bar", pin), ("hammer", hammer), ("engulfing", engulf)):
        out[mask] = name  # later assignments win -> priority engulfing > hammer > pin > harami
    return pd.Series(out, index=df.index, name="pattern")
