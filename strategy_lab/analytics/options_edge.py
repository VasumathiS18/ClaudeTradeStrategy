"""Intraday options edge study.

At each decision time t (every `every_min` minutes), using only data up to t's close:
  - pick the ITM-1 call (ATM - step) and ITM-1 put (ATM + step), strike fixed from then on
  - buy at the open of the next 1-min bar
  - outcome A ("hold"):  -20% premium stop, else exit at the 15:15 bar open
  - outcome C ("1R"):    first of +20% target / -20% stop, else exit at 15:15
    (a bar touching both counts as the stop: conservative)
R = 20% of the entry premium. Gross of costs.
Each sample carries the chain/Greek/regime features known at t, so buckets of a feature can be
compared with the baseline of all samples.
"""
import numpy as np
import pandas as pd

from strategy_lab.indicators.options import add_greeks, buildup, chain_features

STOP, TARGET = 0.20, 0.20


def simulate(bars: pd.DataFrame, entry_i: int, exit_i: int) -> dict:
    """bars: one fixed contract's 1-min bars (positional index). Enter at open of entry_i."""
    o, h, l = (bars[c].to_numpy() for c in ("open", "high", "low"))
    e = o[entry_i]
    if not np.isfinite(e) or e <= 0:
        return {}
    stop, tgt, r = e * (1 - STOP), e * (1 + TARGET), e * STOP
    hold_R, c_R, mfe = None, None, 0.0
    for i in range(entry_i, exit_i):
        if i > entry_i and o[i] <= stop:                     # gapped through the stop
            px = o[i]
            hold_R = hold_R if hold_R is not None else (px - e) / r
            c_R = c_R if c_R is not None else (px - e) / r
            break
        hit_stop = l[i] <= stop
        if c_R is None:
            if i > entry_i and o[i] >= tgt:
                c_R = (o[i] - e) / r
            elif hit_stop:
                c_R = -1.0
            elif h[i] >= tgt:
                c_R = 1.0
        if hit_stop:
            hold_R = -1.0
            break
        mfe = max(mfe, (h[i] - e) / r)
    px_exit = o[exit_i] if exit_i < len(o) else bars["close"].iloc[-1]
    if hold_R is None:
        hold_R = (px_exit - e) / r
    if c_R is None:
        c_R = (px_exit - e) / r
    return {"entry_px": e, "R_hold": hold_R, "R_1to1": c_R, "win_1to1": c_R > 0, "mfe_R": mfe}


def day_samples(day: pd.DataFrame, expiry: pd.Series, every_min: int = 15,
                first: str = "09:30", last: str = "14:30", exit_at: str = "15:15") -> pd.DataFrame:
    g = add_greeks(day, expiry)
    f = chain_features(g)
    contracts = {k: v.set_index("ts").sort_index() for k, v in g.groupby(["opt", "strike"])}
    date = g["ts"].dt.normalize().iloc[0]
    times = pd.date_range(date + pd.Timedelta(first + ":00"), date + pd.Timedelta(last + ":00"),
                          freq=f"{every_min}min")
    exit_ts = date + pd.Timedelta(exit_at + ":00")
    rows = []
    for t in times:
        if t not in f.index:
            continue
        snap = f.loc[t]
        for opt, k in (("CE", snap["atm_strike"] - snap["step"]), ("PE", snap["atm_strike"] + snap["step"])):
            bars = contracts.get((opt, k))
            if bars is None:
                continue
            after = bars.index > t
            if not after.any():
                continue
            entry_i = int(np.argmax(after))
            exit_i = int(np.searchsorted(bars.index, exit_ts))
            if exit_i <= entry_i:
                continue
            res = simulate(bars, entry_i, exit_i)
            if not res:
                continue
            now = bars.loc[:t]
            if now.empty:
                continue
            cur = now.iloc[-1]
            past = now[now.index <= t - pd.Timedelta(minutes=15)]
            p_chg = cur["close"] - past["close"].iloc[-1] if len(past) else np.nan
            oi_chg = cur["oi"] - past["oi"].iloc[-1] if len(past) else np.nan
            rows.append({
                "ts": t, "opt": opt, "strike": k, **res,
                "dte": cur["dte"], "delta": cur["delta"], "iv": cur["iv"],
                "theta_pct_day": cur["theta_day"] / cur["close"] * 100 if cur["close"] > 0 else np.nan,
                "opt_buildup_15m": buildup(pd.Series([p_chg]), pd.Series([oi_chg])).iloc[0]
                if np.isfinite(p_chg) and np.isfinite(oi_chg) else "NA",
                **{c: snap[c] for c in ["spot", "straddle_pct", "atm_iv", "atm_iv_chg", "pcr", "pcr_chg",
                                        "dist_res_steps", "dist_sup_steps", "dist_maxpain_steps",
                                        "spot_ret_15m_bps", "spot_vs_open_bps"]},
                "writer_pressure": (snap["pe_oi_add"] - snap["ce_oi_add"]) / (snap["ce_oi"] + snap["pe_oi"]),
            })
    return pd.DataFrame(rows)


# ---------- bucketing & statistics ----------

QUANTILE_FEATURES = ["pcr", "pcr_chg", "writer_pressure", "atm_iv_chg", "straddle_pct",
                     "spot_ret_15m_bps", "spot_vs_open_bps", "dist_maxpain_steps",
                     "theta_pct_day", "iv"]


def add_buckets(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    for c in QUANTILE_FEATURES:
        s[f"b_{c}"] = pd.qcut(s[c], 5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"], duplicates="drop")
    s["b_dte"] = pd.cut(s["dte"], [-1, 0, 1, 2, 99], labels=["expiry day", "1 day", "2 days", "3+ days"])
    s["b_time"] = pd.cut(s["ts"].dt.hour * 60 + s["ts"].dt.minute, [0, 630, 720, 810, 900],
                         labels=["09:30-10:30", "10:31-12:00", "12:01-13:30", "13:31-14:30"])
    s["b_dist_sup"] = pd.cut(s["dist_sup_steps"], [-99, 0, 1, 3, 99],
                             labels=["below put-OI support", "0-1 step above", "1-3 steps", ">3 steps"])
    s["b_dist_res"] = pd.cut(s["dist_res_steps"], [-99, 0, 1, 3, 99],
                             labels=["above call-OI resistance", "0-1 step below", "1-3 steps", ">3 steps"])
    s["b_opt_buildup_15m"] = s["opt_buildup_15m"]
    for c in ["trend", "vol", "context", "s01_gate"]:
        if c in s:
            s[f"b_{c}"] = s[c].astype(str)
    return s


def _cluster_t(x: pd.Series, days: pd.Series, base_mean: float) -> float:
    """t-stat of (sample mean - base) with a day-clustered standard error
    (entries on the same day overlap, so they are not independent)."""
    res = x - base_mean
    n, m = len(res), res.mean()
    g = (res - m).groupby(days).sum()
    if len(g) < 5:
        return np.nan
    se = np.sqrt((g ** 2).sum() * len(g) / (len(g) - 1)) / n
    return m / se if se > 0 else np.nan


def bucket_table(s: pd.DataFrame, halves: dict[str, tuple[str, str]]) -> pd.DataFrame:
    rows = []
    bcols = [c for c in s.columns if c.startswith("b_")]
    s = s.assign(day=s["ts"].dt.normalize())
    for opt in ("CE", "PE"):
        so = s[s["opt"] == opt]
        for hname, (a, b) in halves.items():
            sh = so[(so["ts"] >= a) & (so["ts"] <= b + " 23:59")]
            base_hold, base_c = sh["R_hold"].mean(), sh["R_1to1"].mean()
            rows.append({"opt": opt, "half": hname, "feature": "ALL", "bucket": "baseline", "n": len(sh),
                         "days": sh["day"].nunique(), "win_1to1_%": sh["win_1to1"].mean() * 100,
                         "avgR_1to1": base_c, "avgR_hold": base_hold, "edgeR_1to1": 0.0, "t_1to1": 0.0})
            for bc in bcols:
                for bucket, x in sh.groupby(bc, observed=True):
                    if len(x) < 30:
                        continue
                    rows.append({
                        "opt": opt, "half": hname, "feature": bc[2:], "bucket": str(bucket), "n": len(x),
                        "days": x["day"].nunique(), "win_1to1_%": x["win_1to1"].mean() * 100,
                        "avgR_1to1": x["R_1to1"].mean(), "avgR_hold": x["R_hold"].mean(),
                        "edgeR_1to1": x["R_1to1"].mean() - base_c,
                        "t_1to1": _cluster_t(x["R_1to1"], x["day"], base_c),
                    })
    return pd.DataFrame(rows).round(3)


def consistency(tbl: pd.DataFrame, h1: str, h2: str, min_days: int = 20) -> pd.DataFrame:
    key = ["opt", "feature", "bucket"]
    a = tbl[tbl["half"] == h1].set_index(key)
    b = tbl[tbl["half"] == h2].set_index(key)
    cols = ["n", "days", "win_1to1_%", "avgR_1to1", "edgeR_1to1", "t_1to1"]
    j = a[cols].join(b[cols], lsuffix="_H1", rsuffix="_H2", how="inner")

    def judge(r):
        if r.name[1] == "ALL":
            return "-"
        if min(r["days_H1"], r["days_H2"]) < min_days or r[["t_1to1_H1", "t_1to1_H2"]].isna().any():
            return "too few"
        same = np.sign(r["edgeR_1to1_H1"]) == np.sign(r["edgeR_1to1_H2"])
        if same and abs(r["t_1to1_H1"]) >= 2 and abs(r["t_1to1_H2"]) >= 2:
            return "CONSISTENT"
        if same and min(abs(r["t_1to1_H1"]), abs(r["t_1to1_H2"])) >= 1.5:
            return "weak, same sign"
        if not same and max(abs(r["t_1to1_H1"]), abs(r["t_1to1_H2"])) >= 2:
            return "FLIPPED"
        return "no edge"

    j["verdict"] = j.apply(judge, axis=1)
    return j.reset_index()
