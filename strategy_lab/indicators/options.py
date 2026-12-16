"""Option Greeks and option-chain features from the rolling 1-min panel.

All chain features at minute t use only rows with ts <= t (OI/price as printed in that minute).
"""
import numpy as np
import pandas as pd
from scipy.special import ndtr

SQRT2PI = np.sqrt(2 * np.pi)
MIN_T = 1.0 / (365 * 24 * 60)  # one minute, in years


def _npdf(x):
    return np.exp(-0.5 * x * x) / SQRT2PI


def bs_greeks(spot, strike, t_years, iv_pct, is_call, r: float = 0.065) -> pd.DataFrame:
    """Black-Scholes price/delta/gamma/theta(per day)/vega(per 1 vol pt). Vectorised."""
    S, K = np.asarray(spot, float), np.asarray(strike, float)
    T = np.maximum(np.asarray(t_years, float), MIN_T)
    sig = np.asarray(iv_pct, float) / 100.0
    sig = np.where(sig > 0.005, sig, np.nan)
    call = np.asarray(is_call, bool)
    sq = sig * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / sq
    d2 = d1 - sq
    disc = np.exp(-r * T)
    price = np.where(call, S * ndtr(d1) - K * disc * ndtr(d2), K * disc * ndtr(-d2) - S * ndtr(-d1))
    delta = np.where(call, ndtr(d1), ndtr(d1) - 1)
    gamma = _npdf(d1) / (S * sq)
    theta_y = -S * _npdf(d1) * sig / (2 * np.sqrt(T)) + np.where(
        call, -r * K * disc * ndtr(d2), r * K * disc * ndtr(-d2))
    vega = S * _npdf(d1) * np.sqrt(T) / 100
    return pd.DataFrame({"bs_price": price, "delta": delta, "gamma": gamma,
                         "theta_day": theta_y / 365, "vega": vega})


def add_greeks(panel: pd.DataFrame, expiry: pd.Series, r: float = 0.065) -> pd.DataFrame:
    """expiry: trading-day -> expiry date. Expiry time taken as 15:30 IST."""
    p = panel.copy()
    exp_dt = p["ts"].dt.normalize().map(expiry) + pd.Timedelta(hours=15, minutes=30)
    p["expiry"] = exp_dt.dt.normalize()
    p["t_years"] = ((exp_dt - p["ts"]).dt.total_seconds() / (365 * 86400)).clip(lower=MIN_T)
    p["dte"] = (p["expiry"] - p["ts"].dt.normalize()).dt.days
    g = bs_greeks(p["spot"], p["strike"], p["t_years"], p["iv"], p["opt"].eq("CE"), r)
    return pd.concat([p.reset_index(drop=True), g], axis=1)


def max_pain(strikes: np.ndarray, ce_oi: np.ndarray, pe_oi: np.ndarray) -> float:
    """Strike minimising total intrinsic value paid to option holders (within given strikes)."""
    K = strikes[:, None]
    pain = (ce_oi[None, :] * np.maximum(K - strikes[None, :], 0)).sum(1) + \
           (pe_oi[None, :] * np.maximum(strikes[None, :] - K, 0)).sum(1)
    return float(strikes[np.argmin(pain)])


def buildup(price_chg: pd.Series, oi_chg: pd.Series) -> pd.Series:
    """Classic OI interpretation for the option itself."""
    return pd.Series(np.select(
        [(price_chg > 0) & (oi_chg > 0), (price_chg > 0) & (oi_chg <= 0),
         (price_chg <= 0) & (oi_chg > 0), (price_chg <= 0) & (oi_chg <= 0)],
        ["LONG_BUILDUP", "SHORT_COVERING", "SHORT_BUILDUP", "LONG_UNWINDING"], default="NA"),
        index=price_chg.index)


def _first_seen(wide: pd.DataFrame) -> pd.Series:
    """Per column, the first non-NaN value (the strike's first print of the day)."""
    return wide.apply(lambda c: c.loc[c.first_valid_index()] if c.first_valid_index() is not None else np.nan)


def chain_features(day: pd.DataFrame) -> pd.DataFrame:
    """Per-minute chain snapshot features for one trading day's panel (both CE and PE)."""
    d = day.sort_values("ts")
    step = float(np.median(np.diff(np.sort(d["strike"].unique())))) if d["strike"].nunique() > 1 else np.nan
    oi = d.pivot_table(index="ts", columns=["opt", "strike"], values="oi", aggfunc="last")
    # a strike that drifts out of the ATM±N window keeps its last seen OI (no future data used)
    oi = oi.ffill()
    strikes = oi.columns.get_level_values("strike").unique().sort_values()
    ce = oi["CE"].reindex(columns=strikes)
    pe = oi["PE"].reindex(columns=strikes)
    spot = d.groupby("ts")["spot"].last()
    atm = d[d["offset"] == 0].groupby(["ts", "opt"])[["strike", "close", "iv"]].last().unstack("opt")

    f = pd.DataFrame(index=oi.index)
    f["spot"] = spot
    f["step"] = step
    f["atm_strike"] = atm[("strike", "CE")]
    f["straddle_pct"] = (atm[("close", "CE")] + atm[("close", "PE")]) / spot * 100
    f["atm_iv"] = (atm[("iv", "CE")] + atm[("iv", "PE")]) / 2
    f["atm_iv_chg"] = f["atm_iv"] - f["atm_iv"].iloc[:15].median()  # vs first 15 minutes

    f["ce_oi"], f["pe_oi"] = ce.sum(1), pe.sum(1)
    f["pcr"] = f["pe_oi"] / f["ce_oi"]
    f["pcr_chg"] = f["pcr"] - f["pcr"].iloc[0]
    f["res_strike"] = ce.idxmax(axis=1)   # highest call OI strike
    f["sup_strike"] = pe.idxmax(axis=1)   # highest put OI strike
    f["dist_res_steps"] = (f["res_strike"] - spot) / step
    f["dist_sup_steps"] = (spot - f["sup_strike"]) / step
    # OI added since each strike was first seen today (strikes entering the window later
    # are measured from their first print, so window drift doesn't count as new OI)
    f["ce_oi_add"] = (ce - _first_seen(ce)).sum(1)
    f["pe_oi_add"] = (pe - _first_seen(pe)).sum(1)

    k = strikes.to_numpy(float)
    call_pay = np.maximum(k[None, :] - k[:, None], 0)   # [held strike, settle strike]
    put_pay = np.maximum(k[:, None] - k[None, :], 0)
    pain = ce.fillna(0).to_numpy() @ call_pay + pe.fillna(0).to_numpy() @ put_pay
    f["max_pain"] = k[np.argmin(pain, axis=1)]
    f["dist_maxpain_steps"] = (spot - f["max_pain"]) / step

    f["spot_ret_15m_bps"] = (spot / spot.shift(15) - 1) * 1e4
    f["spot_vs_open_bps"] = (spot / spot.iloc[0] - 1) * 1e4
    return f
