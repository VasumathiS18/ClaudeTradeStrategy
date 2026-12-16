"""Does a higher-timeframe condition (known at day t close) shift day t+1's intraday move?

Outcome is what an intraday call buyer entering near the open experiences on day t+1:
  oc_bps   = (close / open - 1) * 1e4         open -> close
  up_bps   = (high / open - 1) * 1e4          best move in favour
  dn_bps   = (1 - low / open) * 1e4           worst move against
  stop_hit = dn_bps >= stop_bps               spot proxy of the 20% premium stop
Edges are measured against the same period's all-days baseline, so market drift is netted out.
"""
import numpy as np
import pandas as pd

from strategy_lab.data.resample import align_to_daily, resample
from strategy_lab.indicators.core import rsi


def build_features(daily: pd.DataFrame, reg: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=daily.index)
    o, h, l, c = (daily[k] for k in ["open", "high", "low", "close"])
    rng = (h - l).replace(0, np.nan)

    w = resample(daily, "W")
    w["rsi"] = rsi(w["close"], 14)
    wk = align_to_daily(daily.index, w, ["rsi"])["rsi"]
    f["w_rsi"] = wk
    f["w_rsi_min3"] = wk.rolling(15, min_periods=1).min()  # lowest weekly RSI seen over ~3 weeks

    f["trend"], f["vol"], f["context"] = reg["trend"], reg["vol"], reg["context"]
    f["dd_ath"] = reg["dd_from_ath"]
    f["close_pos"] = (c - l) / rng                         # 0 = closed at low, 1 = at high
    f["ret1"] = c.pct_change()
    f["brk5"] = c > h.shift(1).rolling(5).max()
    f["bdn5"] = c < l.shift(1).rolling(5).min()

    # next-day outcomes
    nxt = daily.shift(-1)
    f["oc_bps"] = (nxt["close"] / nxt["open"] - 1) * 1e4
    f["up_bps"] = (nxt["high"] / nxt["open"] - 1) * 1e4
    f["dn_bps"] = (1 - nxt["low"] / nxt["open"]) * 1e4
    return f.dropna(subset=["oc_bps", "w_rsi"])


def conditions(f: pd.DataFrame) -> dict[str, pd.Series]:
    ath_ok = f["dd_ath"] <= 0.15
    return {
        "ALL DAYS (baseline)": pd.Series(True, index=f.index),
        "Trend UP": f["trend"] == "UP",
        "Trend SIDEWAYS": f["trend"] == "SIDEWAYS",
        "Trend DOWN": f["trend"] == "DOWN",
        "Vol LOW": f["vol"] == "LOW",
        "Vol HIGH": f["vol"] == "HIGH",
        "Near ATH (<5%)": f["context"] == "NEAR_ATH",
        "Correction (>15% off ATH)": f["context"] == "CORRECTION",
        "Weekly RSI <= 40": f["w_rsi"] <= 40,
        "Weekly RSI >= 60": f["w_rsi"] >= 60,
        "S01 filter: <=15% off ATH & wRSI<=40 (3w)": ath_ok & (f["w_rsi_min3"] <= 40),
        "S01 filter + daily close > 5d high": ath_ok & (f["w_rsi_min3"] <= 40) & f["brk5"],
        "Prev day closed near high (top 20%)": f["close_pos"] >= 0.8,
        "Prev day closed near low (bottom 20%)": f["close_pos"] <= 0.2,
        "Prev day up > 1%": f["ret1"] > 0.01,
        "Prev day down > 1%": f["ret1"] < -0.01,
        "Prev close > 5-day high (breakout)": f["brk5"],
        "Prev close < 5-day low (breakdown)": f["bdn5"],
        "Trend UP & prev day down > 0.5% (dip)": (f["trend"] == "UP") & (f["ret1"] < -0.005),
    }


def _stats(x: pd.DataFrame, base: pd.DataFrame, stop_bps: float) -> dict:
    n = len(x)
    if n == 0:
        return {"n": 0}
    oc = x["oc_bps"]
    diff = oc.mean() - base["oc_bps"].mean()
    se = np.sqrt(oc.var(ddof=1) / n + base["oc_bps"].var(ddof=1) / len(base)) if n > 1 else np.nan
    return {
        "n": n,
        "up_close_%": round((oc > 0).mean() * 100, 1),
        "mean_oc_bps": round(oc.mean(), 1),
        "edge_bps": round(diff, 1),
        "t_edge": round(diff / se, 2) if se and se > 0 else np.nan,
        "avg_up_bps": round(x["up_bps"].mean(), 1),
        "avg_dn_bps": round(x["dn_bps"].mean(), 1),
        "stop_hit_%": round((x["dn_bps"] >= stop_bps).mean() * 100, 1),
        "clean_run_%": round(((x["dn_bps"] < stop_bps) & (x["up_bps"] >= 2 * stop_bps)).mean() * 100, 1),
    }


def run(f: pd.DataFrame, periods: dict[str, tuple[str, str]], stop_bps: float) -> pd.DataFrame:
    rows = []
    conds = conditions(f)
    for pname, (a, b) in periods.items():
        fp = f.loc[a:b]
        for cname, mask in conds.items():
            rows.append({"period": pname, "condition": cname, **_stats(fp[mask.loc[fp.index]], fp, stop_bps)})
    return pd.DataFrame(rows)


def verdict(tbl: pd.DataFrame, pre: str, post: str, min_n: int = 30) -> pd.DataFrame:
    a = tbl[tbl["period"] == pre].set_index("condition")
    b = tbl[tbl["period"] == post].set_index("condition")
    out = pd.DataFrame({
        "n_pre": a["n"], "edge_pre_bps": a["edge_bps"], "t_pre": a["t_edge"],
        "n_post": b["n"], "edge_post_bps": b["edge_bps"], "t_post": b["t_edge"],
        "clean_run_pre_%": a["clean_run_%"], "clean_run_post_%": b["clean_run_%"],
    })

    def judge(r):
        if r.name.startswith("ALL DAYS"):
            return "-"
        if r["n_post"] < min_n:
            return "TOO FEW (post)"
        same = np.sign(r["edge_pre_bps"]) == np.sign(r["edge_post_bps"])
        if same and abs(r["t_pre"]) >= 2 and abs(r["t_post"]) >= 2:
            return "CONSISTENT EDGE"
        if same and abs(r["t_post"]) >= 1.5:
            return "weak, same sign"
        if not same and abs(r["t_pre"]) >= 2:
            return "EDGE FLIPPED"
        return "no edge"

    out["verdict"] = out.apply(judge, axis=1)
    return out
