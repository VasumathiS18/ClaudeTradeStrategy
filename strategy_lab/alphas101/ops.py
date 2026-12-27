"""Operators of the paper (Appendix A.1) for ONE time series.

The paper ranks, scales and industry-neutralises across a basket of stocks. A single index has no
basket, so those three operators use the index's own recent past instead:
  rank(x)          -> percentile of today's x within the last `window` bars (0..1]
  scale(x)         -> x / sum(|x|) over the last `window` bars
  indneutralize(x) -> x minus its mean over the last `window` bars
Every operator uses the current and earlier bars only.
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def _n(d) -> int:
    """Paper: a non-integer number of days d is converted to floor(d)."""
    return max(int(np.floor(d)), 1)


def _roll(x: pd.Series, d: int, fn) -> pd.Series:
    """Apply `fn` to the (n-d+1, d) matrix of trailing windows; the first d-1 rows are NaN."""
    out = np.full(len(x), np.nan)
    if len(x) >= d:
        out[d - 1:] = fn(sliding_window_view(x.to_numpy(float), d))
    return pd.Series(out, index=x.index)


def delay(x, d):
    return x.shift(_n(d))


def delta(x, d):
    return x - x.shift(_n(d))


def ts_sum(x, d):
    return _roll(x, _n(d), lambda w: w.sum(axis=1))


def ts_mean(x, d):
    return ts_sum(x, d) / _n(d)


def ts_min(x, d):
    return x.rolling(_n(d)).min()


def ts_max(x, d):
    return x.rolling(_n(d)).max()


def product(x, d):
    return _roll(x, _n(d), lambda w: w.prod(axis=1))


def stddev(x, d):
    return _roll(x, _n(d), lambda w: w.std(axis=1, ddof=1))


def _arg(x, d, pick):
    def fn(w):
        bad = np.isnan(w).any(axis=1)
        r = pick(np.where(np.isnan(w), 0.0, w), axis=1) + 1.0
        r[bad] = np.nan
        return r
    return _roll(x, _n(d), fn)


def ts_argmax(x, d):
    """1 = oldest bar of the window ... d = current bar."""
    return _arg(x, d, np.argmax)


def ts_argmin(x, d):
    return _arg(x, d, np.argmin)


def ts_rank(x, d):
    """Rank of the current value in the last d bars, as a share of d (0..1]."""
    return x.rolling(_n(d)).rank(pct=True)


def decay_linear(x, d):
    d = _n(d)
    w = np.arange(1, d + 1, dtype=float)
    return _roll(x, d, lambda m: m @ (w / w.sum()))


def covariance(x, y, d):
    d = _n(d)
    out = np.full(len(x), np.nan)
    a, b = (sliding_window_view(s.to_numpy(float), d) for s in (x, y))
    out[d - 1:] = ((a - a.mean(1, keepdims=True)) * (b - b.mean(1, keepdims=True))).sum(1) / max(d - 1, 1)
    return pd.Series(out, index=x.index)


def correlation(x, y, d):
    """Pearson correlation; a window in which either input is constant gives 0 (no relationship)."""
    d = _n(d)
    out = np.full(len(x), np.nan)
    a, b = (sliding_window_view(s.to_numpy(float), d) for s in (x, y))
    da, db = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    den = np.sqrt((da ** 2).sum(1) * (db ** 2).sum(1))
    flat = (np.ptp(a, axis=1) == 0) | (np.ptp(b, axis=1) == 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(flat, 0.0, (da * db).sum(1) / den)
    out[d - 1:] = np.clip(r, -1, 1)
    return pd.Series(out, index=x.index)


def signedpower(x, a):
    return np.sign(x) * np.abs(x) ** a


def emin(a, b):
    """Element-wise min; NaN if either side is NaN."""
    return pd.Series(np.minimum(a, b), index=a.index)


def emax(a, b):
    return pd.Series(np.maximum(a, b), index=a.index)


def lt(a, b):
    """a < b as 0/1, NaN where either side is unknown."""
    return (a < b).astype(float).where(a.notna() & b.notna())


def where(cond, a, b):
    """cond ? a : b, where cond is a 0/1/NaN series."""
    out = pd.Series(np.where(cond == 1, a, b), index=cond.index, dtype=float)
    return out.where(cond.notna())
