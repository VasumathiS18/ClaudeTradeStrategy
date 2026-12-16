"""Market regime per daily bar, using only data up to and including that bar.

trend:   UP / DOWN / SIDEWAYS   (close vs SMA200, SMA50 slope, ADX)
vol:     LOW / NORMAL / HIGH    (ATR%/close or India VIX percentile over trailing window)
context: NEAR_ATH / PULLBACK / CORRECTION  (close vs running max high)
key:     "TREND|VOL"; bars in indicator warm-up get "NA".
"""
import numpy as np
import pandas as pd

from strategy_lab.indicators.core import adx, atr, rolling_pct_rank, sma


def classify(daily: pd.DataFrame, cfg: dict, vix: pd.DataFrame | None = None) -> pd.DataFrame:
    c = daily["close"]
    out = pd.DataFrame(index=daily.index)
    out["close"] = c
    out["sma_long"] = sma(c, cfg["sma_long"])
    out["sma_mid"] = sma(c, cfg["sma_mid"])
    out["sma_mid_slope"] = out["sma_mid"] - out["sma_mid"].shift(cfg["slope_lookback"])
    out["adx"] = adx(daily, cfg["adx_len"])

    up = (c > out["sma_long"]) & (out["sma_mid_slope"] > 0) & (out["adx"] >= cfg["adx_min"])
    dn = (c < out["sma_long"]) & (out["sma_mid_slope"] < 0) & (out["adx"] >= cfg["adx_min"])
    trend_ready = out[["sma_long", "sma_mid_slope", "adx"]].notna().all(axis=1)
    out["trend"] = np.select([~trend_ready, up, dn], ["NA", "UP", "DOWN"], default="SIDEWAYS")

    if cfg.get("vol_source") == "vix" and vix is not None:
        vol_series = vix["close"].reindex(daily.index).ffill()
    else:
        vol_series = atr(daily, cfg["atr_len"]) / c
    out["vol_metric"] = vol_series
    out["vol_pct"] = rolling_pct_rank(vol_series, cfg["vol_window"])
    out["vol"] = np.select(
        [out["vol_pct"].isna(), out["vol_pct"] < cfg["vol_low_pct"], out["vol_pct"] > cfg["vol_high_pct"]],
        ["NA", "LOW", "HIGH"], default="NORMAL")

    ath = daily["high"].cummax()
    out["dd_from_ath"] = 1 - c / ath
    out["context"] = np.select(
        [out["dd_from_ath"] < cfg["ctx_near_ath"], out["dd_from_ath"] <= cfg["ctx_correction"]],
        ["NEAR_ATH", "PULLBACK"], default="CORRECTION")

    ready = (out["trend"] != "NA") & (out["vol"] != "NA")
    out["regime_key"] = np.where(ready, out["trend"] + "|" + out["vol"], "NA")
    return out


def timeline(reg: pd.DataFrame, col: str = "regime_key") -> pd.DataFrame:
    """Contiguous date ranges with the same label."""
    r = reg[reg[col] != "NA"]
    seg_id = (r[col] != r[col].shift()).cumsum()
    g = r.groupby(seg_id)
    return pd.DataFrame({
        col: g[col].first(),
        "start": g.apply(lambda x: x.index.min().date()),
        "end": g.apply(lambda x: x.index.max().date()),
        "bars": g.size(),
        "close_start": g["close"].first().round(2),
        "close_end": g["close"].last().round(2),
    }).reset_index(drop=True).assign(
        chg_pct=lambda d: ((d["close_end"] / d["close_start"] - 1) * 100).round(2))


def time_share(reg: pd.DataFrame, col: str) -> pd.DataFrame:
    r = reg[reg[col] != "NA"] if col != "context" else reg[reg["regime_key"] != "NA"]
    segs = timeline(r, col)
    s = r[col].value_counts()
    out = pd.DataFrame({"bars": s, "pct_time": (s / s.sum() * 100).round(1)})
    out["segments"] = segs.groupby(col).size()
    out["median_seg_bars"] = segs.groupby(col)["bars"].median()
    # next-20-day forward return is descriptive only (never used for signals)
    fwd = (r["close"].shift(-20) / r["close"] - 1) * 100
    out["avg_fwd20_pct"] = fwd.groupby(r[col]).mean().round(2)
    out.index.name = col
    return out.sort_values("bars", ascending=False)


def smoothed_timeline(reg: pd.DataFrame, col: str = "regime_key", min_bars: int = 10) -> pd.DataFrame:
    """Readable view: merge segments shorter than `min_bars` into the previous segment.
    Display only — trades are always tagged with the raw daily label."""
    segs = timeline(reg, col).to_dict("records")
    merged = []
    for s in segs:
        if merged and (s["bars"] < min_bars or merged[-1][col] == s[col]):
            m = merged[-1]
            m["end"], m["bars"], m["close_end"] = s["end"], m["bars"] + s["bars"], s["close_end"]
        else:
            merged.append(dict(s))
    out = pd.DataFrame(merged)
    out["chg_pct"] = ((out["close_end"] / out["close_start"] - 1) * 100).round(2)
    return out
