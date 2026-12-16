"""Basic indicators. All are causal: value at bar t uses bars <= t only."""
import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing (RMA), seeded with the simple mean of the first n values."""
    vals = s.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    valid = np.flatnonzero(~np.isnan(vals))
    if len(valid) < n:
        return pd.Series(out, index=s.index)
    start = valid[0]
    seed = start + n - 1
    out[seed] = np.mean(vals[start:seed + 1])
    for i in range(seed + 1, len(vals)):
        out[i] = (out[i - 1] * (n - 1) + vals[i]) / n
    return pd.Series(out, index=s.index)


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]
    return tr


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return wilder(true_range(df), n)


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    gain, loss = d.clip(lower=0), (-d).clip(lower=0)
    ag, al = wilder(gain.iloc[1:], n), wilder(loss.iloc[1:], n)
    rs = ag / al
    out = 100 - 100 / (1 + rs)
    out[al == 0] = 100.0
    return out.reindex(close.index)


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index).iloc[1:]
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index).iloc[1:]
    tr = true_range(df).iloc[1:]
    atr_ = wilder(tr, n)
    pdi = 100 * wilder(plus_dm, n) / atr_
    mdi = 100 * wilder(minus_dm, n) / atr_
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return wilder(dx, n).reindex(df.index)


def rolling_pct_rank(s: pd.Series, window: int) -> pd.Series:
    """Percentile (0-100) of today's value within the trailing `window` values incl. today."""
    return s.rolling(window, min_periods=window).rank(pct=True) * 100
