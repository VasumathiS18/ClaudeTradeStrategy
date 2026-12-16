"""Intraday regime classifier on 3-min bars (zero look-ahead).

Inputs: 1-min NIFTY spot OHLC (data/fetch.load_intraday) and the 1-min weekly option panel
(ATM+-10 strikes, IV per contract). Output: one row per 3-min bar, labelled by its CLOSE time
(09:18 covers 09:15-09:17, last bar 15:30 covers 15:27-15:29).

1. Causality  Every value at bar t uses data <= t only. Bars 09:18, 09:21, 09:24 are
              'OPENING_BUFFER'; classification starts at 09:27.
              Percentile rank vs the N prior matching observations:
                  rank_t = count(X_hist <= X_t) / (N + 1)      (NaN until N priors exist)
2. vol_regime NATR = Wilder ATR(14) on 3-min spot (continuous across sessions) / close x 100,
              ranked vs the prior 30 trading days at the same HH:MM.
              <= 0.333 LOW, <= 0.667 NORMAL, else HIGH.
3. trend_regime  Wilder ADX(14), 20-EMA slope = (EMA[t] - EMA[t-3]) / close[t] x 100 (both
              continuous), SessionAnchor = running mean of typical price (H+L+C)/3 of the
              session's 3-min bars from 09:15 to t.
              UP: ADX >= 20 & slope > 0.04 & close > anchor; DOWN: ADX >= 20 & slope < -0.04 &
              close < anchor; else SIDEWAYS.
4. iv_regime  At each bar close (last 1-min row of the window), BS delta from each contract's
              IV; call IV interpolated linearly at delta +0.50 between the two strikes that
              bracket it, put IV likewise at -0.50; ATM_IV = mean of the two. DTE = calendar days
              to the contract's expiry, bucketed {0, 1, 2, >=3}; ATM_IV ranked vs the prior 15
              observations with the same HH:MM and DTE bucket.
              <= 0.333 CHEAP, <= 0.667 NORMAL, else EXPENSIVE.
5. Hysteresis Per column and session: confirmed label starts as the raw label at 09:27 and
              changes only when the raw label is the same on 2 consecutive bars.
Labels are 'NA' while a rank or indicator is still warming up.
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from strategy_lab.indicators.core import adx, atr
from strategy_lab.indicators.options import add_greeks

BUFFER = "OPENING_BUFFER"
BUFFER_LABELS = ("09:18", "09:21", "09:24")


# ---------------------------------------------------------------- helpers
def clean_spot(m1: pd.DataFrame, trading_days) -> pd.DataFrame:
    """Session minutes only (09:15-15:29), on the minute, trading days only."""
    d = m1.copy()
    exact = d.index.second == 0
    d = d[exact]                                        # drop off-second duplicate prints
    hhmm = d.index.strftime("%H:%M")
    d = d[(hhmm >= "09:15") & (hhmm <= "15:29")]
    keep = d.index.normalize().isin(pd.DatetimeIndex(trading_days))
    return d[keep][["open", "high", "low", "close"]]


def to_3min(m1: pd.DataFrame) -> pd.DataFrame:
    """1-min bars labelled by start -> 3-min bars labelled by close (09:15 is on the 3-min grid)."""
    b = m1.resample("3min", closed="left", label="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"})
    return b.dropna()


def prior_rank(x: np.ndarray, n: int) -> np.ndarray:
    """count(x[i-n:i] <= x[i]) / (n + 1) for i >= n, else NaN. x must be NaN-free."""
    out = np.full(len(x), np.nan)
    if len(x) > n:
        hist = sliding_window_view(x, n)[:-1]           # rows i-n .. i-1 for i = n .. len-1
        out[n:] = (hist <= x[n:, None]).sum(axis=1) / (n + 1)
    return out


def ranked(values: pd.Series, keys: list, n: int) -> pd.Series:
    """Rank each value against the n prior non-NaN values sharing the same keys (time-ordered)."""
    v = values.dropna()
    k = pd.DataFrame({c: s.reindex(v.index) for c, s in zip(range(len(keys)), keys)})
    out = pd.Series(np.nan, index=values.index)
    for _, idx in v.groupby([k[c] for c in k.columns]).groups.items():
        idx = idx.sort_values()
        out.loc[idx] = prior_rank(v.loc[idx].to_numpy(float), n)
    return out


def bucket3(r: pd.Series, lo: str, mid: str, hi: str) -> pd.Series:
    return pd.Series(np.select([r <= 0.333, r <= 0.667, r > 0.667], [lo, mid, hi], "NA"), index=r.index)


def confirm(raw: pd.Series, session: pd.Series, active: pd.Series) -> pd.Series:
    """2-bar confirmation, restarted every session at its first active bar."""
    same_prev = (raw == raw.shift(1)) & (session == session.shift(1)) & active.shift(1, fill_value=False)
    first = active & ~(active.shift(1, fill_value=False) & (session == session.shift(1)))
    c = raw.where(same_prev | first)
    c = c.groupby(session).ffill()
    return c.where(active, BUFFER)


# ---------------------------------------------------------------- spot regimes
def spot_features(bars: pd.DataFrame, p: dict | None = None) -> pd.DataFrame:
    p = {"atr": 14, "adx": 14, "ema": 20, "slope_bars": 3, "vol_days": 30, **(p or {})}
    f = bars.copy()
    f["session"] = f.index.normalize()
    f["hhmm"] = f.index.strftime("%H:%M")
    f["natr"] = atr(bars, p["atr"]) / bars["close"] * 100
    f["adx"] = adx(bars, p["adx"])
    ema = bars["close"].ewm(span=p["ema"], adjust=False).mean()
    f["ema_slope"] = (ema - ema.shift(p["slope_bars"])) / bars["close"] * 100
    tp = (bars["high"] + bars["low"] + bars["close"]) / 3
    f["anchor"] = tp.groupby(f["session"]).cumsum() / tp.groupby(f["session"]).cumcount().add(1)
    f["natr_rank"] = ranked(f["natr"], [f["hhmm"]], p["vol_days"])
    return f


# ---------------------------------------------------------------- IV at 50 delta
def _iv_at_delta(delta: np.ndarray, iv: np.ndarray, target: float) -> np.ndarray:
    """Rows = bar closes, columns = strikes ascending. Linear IV at `target` delta between the
    first adjacent strike pair whose deltas bracket it (delta falls as strike rises)."""
    d = delta - target
    a, b = d[:, :-1], d[:, 1:]
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(iv[:, :-1]) & np.isfinite(iv[:, 1:]) & (a >= 0) & (b <= 0)
    has = ok.any(axis=1)
    j = np.argmax(ok, axis=1)
    r = np.arange(len(d))
    d0, d1 = delta[r, j], delta[r, j + 1]
    v0, v1 = iv[r, j], iv[r, j + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(d1 != d0, (target - d0) / (d1 - d0), 0.5)
    return np.where(has, v0 + w * (v1 - v0), np.nan)


def day_atm_iv(day: pd.DataFrame, expiry: pd.Series) -> pd.DataFrame:
    """ATM_IV (50-delta) at every 3-min close of one day's panel."""
    date = day["ts"].dt.normalize().iloc[0]
    mins = (day["ts"] - (date + pd.Timedelta("09:15:00"))).dt.total_seconds() // 60
    last = day[(mins % 3 == 2) & (mins >= 0)]               # last 1-min row of each 3-min window
    g = add_greeks(last, expiry)
    g["label"] = g["ts"] + pd.Timedelta(minutes=1)
    out = {}
    for opt, target in (("CE", 0.5), ("PE", -0.5)):
        s = g[g["opt"] == opt]
        dm = s.pivot_table(index="label", columns="strike", values="delta", aggfunc="last").sort_index(axis=1)
        im = s.pivot_table(index="label", columns="strike", values="iv", aggfunc="last").reindex_like(dm)
        out[opt] = pd.Series(_iv_at_delta(dm.to_numpy(), im.to_numpy(), target), index=dm.index)
    res = pd.DataFrame({"call_iv50": out["CE"], "put_iv50": out["PE"]})
    res["atm_iv"] = res.mean(axis=1, skipna=False)
    res["dte"] = int(g["dte"].iloc[0])
    return res


# ---------------------------------------------------------------- assemble
def classify(spot_bars: pd.DataFrame, iv: pd.DataFrame | None = None, p: dict | None = None) -> pd.DataFrame:
    p = {"iv_obs": 15, "adx_min": 20, "slope_min": 0.04, **(p or {})}
    f = spot_features(spot_bars, p)
    active = ~f["hhmm"].isin(BUFFER_LABELS)

    f["vol_raw"] = bucket3(f["natr_rank"], "LOW", "NORMAL", "HIGH")
    warm = f[["adx", "ema_slope", "anchor"]].isna().any(axis=1)
    up = (f["adx"] >= p["adx_min"]) & (f["ema_slope"] > p["slope_min"]) & (f["close"] > f["anchor"])
    dn = (f["adx"] >= p["adx_min"]) & (f["ema_slope"] < -p["slope_min"]) & (f["close"] < f["anchor"])
    f["trend_raw"] = np.where(warm, "NA", np.where(up, "UP", np.where(dn, "DOWN", "SIDEWAYS")))

    if iv is not None and not iv.empty:
        f = f.join(iv[["call_iv50", "put_iv50", "atm_iv", "dte"]])
        f["dte_bucket"] = np.where(f["dte"].isna(), np.nan, np.minimum(f["dte"], 3))
        f["iv_rank"] = ranked(f["atm_iv"], [f["hhmm"], f["dte_bucket"]], p["iv_obs"])
        f["iv_raw"] = bucket3(f["iv_rank"], "CHEAP", "NORMAL", "EXPENSIVE")
    else:
        f["iv_raw"] = "NA"

    for col in ("vol", "trend", "iv"):
        raw = f[f"{col}_raw"].where(active, BUFFER)
        f[f"{col}_regime"] = confirm(raw, f["session"], active)
    f["regime_state"] = np.where(active, f["vol_regime"] + "|" + f["trend_regime"] + "|" + f["iv_regime"], BUFFER)
    return f
