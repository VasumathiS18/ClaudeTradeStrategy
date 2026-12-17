"""Indicators on the continuous NIFTY 3-min series (state carried across days). All causal."""
import numpy as np
import pandas as pd


def resample(spot_1m: pd.DataFrame, minutes: int = 3, origin: str = "09:15") -> pd.DataFrame:
    """N-min OHLC from 1-min bars, aligned to 09:15 each day; label = candle start, 'close_time' = start + N."""
    t = spot_1m.index
    base = t.normalize() + pd.Timedelta(origin + ":00")
    k = ((t - base) // pd.Timedelta(minutes=minutes)).astype(int)
    lab = base + pd.to_timedelta(k * minutes, unit="min")
    g = spot_1m.groupby(lab)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last()})
    out.index.name = "ts"
    out["close_time"] = out.index + pd.Timedelta(minutes=minutes)
    return out


def rma(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder's moving average, seeded with the simple mean of the first n values."""
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    out[n - 1] = x[:n].mean()
    for i in range(n, len(x)):
        out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def true_range(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    tr[0] = h[0] - l[0]
    return tr


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    return pd.Series(rma(true_range(h, l, c), n), index=df.index)


def supertrend(df: pd.DataFrame, n: int = 10, mult: float = 2.0) -> pd.DataFrame:
    """Standard SuperTrend (Wilder ATR). Returns st (active band), st_dir (+1 up / -1 down), st_flip_age."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    a = rma(true_range(h, l, c), n)
    mid = (h + l) / 2
    bu, bl = mid + mult * a, mid - mult * a
    m = len(c)
    fu, fl, line, d = (np.full(m, np.nan) for _ in range(4))
    for i in range(n - 1, m):
        if i == n - 1:
            fu[i], fl[i], d[i] = bu[i], bl[i], 1
        else:
            fu[i] = bu[i] if (bu[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
            fl[i] = bl[i] if (bl[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
            if d[i - 1] == 1:
                d[i] = -1 if c[i] < fl[i] else 1
            else:
                d[i] = 1 if c[i] > fu[i] else -1
        line[i] = fl[i] if d[i] == 1 else fu[i]
    age = np.zeros(m)                                     # candles since the last direction change
    for i in range(1, m):
        age[i] = age[i - 1] + 1 if d[i] == d[i - 1] else 0
    return pd.DataFrame({"st": line, "st_dir": d, "st_age": age, "atr": a}, index=df.index)


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder RSI; first value at bar n (needs n changes)."""
    c = close.to_numpy(float)
    dlt = np.diff(c)
    ag, al = rma(np.clip(dlt, 0, None), n), rma(np.clip(-dlt, 0, None), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(al == 0, 100.0, 100 - 100 / (1 + ag / al))
    r[np.isnan(ag)] = np.nan
    return pd.Series(np.r_[np.nan, r], index=close.index)


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = close.rolling(n).mean()
    sd = close.rolling(n).std(ddof=0)
    up, lo = mid + k * sd, mid - k * sd
    return pd.DataFrame({"bb_up": up, "bb_lo": lo, "bb_pctb": (close - lo) / (up - lo)})


def pivots(daily: pd.DataFrame) -> pd.DataFrame:
    """Traditional floor pivots for each day from the PREVIOUS row's H/L/C."""
    h, l, c = (daily[k].shift(1) for k in ("high", "low", "close"))
    p = (h + l + c) / 3
    return pd.DataFrame({"P": p, "R1": 2 * p - l, "S1": 2 * p - h, "R2": p + (h - l), "S2": p - (h - l),
                         "prev_high": h, "prev_low": l, "prev_close": c}, index=daily.index)
