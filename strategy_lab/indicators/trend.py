"""Trend indicators (causal: value at bar t uses bars <= t)."""
import numpy as np
import pandas as pd

from strategy_lab.indicators.core import atr


def supertrend(df: pd.DataFrame, n: int = 10, mult: float = 3.0) -> pd.DataFrame:
    """Classic Supertrend on Wilder ATR(n). Returns line and direction (+1 up / -1 down).

    basic bands = (H+L)/2 -/+ mult x ATR; the final lower band only rises while close stays above
    it, the final upper band only falls while close stays below it; direction flips when the
    close crosses the active band.
    """
    a = atr(df, n).to_numpy()
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    mid = (h + l) / 2
    bu, bl = mid + mult * a, mid - mult * a
    fu, fl = np.full(len(c), np.nan), np.full(len(c), np.nan)
    d = np.zeros(len(c))
    line = np.full(len(c), np.nan)
    start = int(np.argmax(np.isfinite(a))) if np.isfinite(a).any() else len(c)
    for i in range(start, len(c)):
        if i == start:
            fu[i], fl[i], d[i] = bu[i], bl[i], 1
        else:
            fu[i] = bu[i] if (bu[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
            fl[i] = bl[i] if (bl[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
            if d[i - 1] == 1:
                d[i] = -1 if c[i] < fl[i] else 1
            else:
                d[i] = 1 if c[i] > fu[i] else -1
        line[i] = fl[i] if d[i] == 1 else fu[i]
    return pd.DataFrame({"st_line": line, "st_dir": np.where(np.isfinite(line), d, np.nan)}, index=df.index)
