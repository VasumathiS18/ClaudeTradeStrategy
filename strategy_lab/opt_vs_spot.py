"""Spot candle vs ITM-1 option candle on the same 3-min bucket, 2026, with Black-Scholes attribution.

Writes reports/opt_spot_3min_{SYMBOL}.parquet: one row per (3-min bucket, CE/PE) with spot body/ATR,
option body %, IV change and the delta/gamma, vega and theta parts of the premium change.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from strategy_lab.data.fetch import load_intraday
from strategy_lab.data.options_fetch import load_panel
from strategy_lab.data.expiry import expiry_calendar

sym = sys.argv[1]
START, END = "2026-01-01", "2026-12-16"

s = load_intraday(sym, refresh=False)
s = s[(s.index >= START) & (s.index < END)]
s = s[(s.index.time >= pd.Timestamp("09:15").time()) & (s.index.time < pd.Timestamp("15:30").time())]
day = s.index.normalize()
bk = s.index.floor("3min")   # 3-min grid aligns with 09:15
sp = s.groupby(bk).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
tr = pd.concat([sp.high - sp.low, (sp.high - sp.close.shift()).abs(), (sp.low - sp.close.shift()).abs()], axis=1).max(axis=1)
sp["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean().shift()          # ATR known before the bar
sp["body_atr"] = (sp.close - sp.open) / sp.atr
sp["pclose"] = sp.close.groupby(sp.index.normalize()).shift()
sp["range_atr"] = (sp.high - sp.low) / sp.atr

p = load_panel(sym, "2025-12-28", END)
p = p[(p.ts >= START) & (p.ts < END)].drop_duplicates(["ts", "opt", "strike"])
step = float(np.median(np.diff(np.sort(p.strike.unique()))))
atm = p[(p.offset == 0) & (p.opt == "CE")].groupby("ts").strike.last()
pdays = p.ts.dt.normalize()
p["bk"] = p.ts.dt.floor("3min")
ob = p.groupby(["bk", "opt", "strike"]).agg(o=("open", "first"), c=("close", "last"), iv0=("iv", "first"),
                                             iv1=("iv", "last"), vol=("volume", "sum"), n=("close", "size")).reset_index()
ob = ob.sort_values("bk")
g_ = ob.groupby(["opt", "strike", ob.bk.dt.normalize()])
ob["pc"] = g_.c.shift().where(g_.bk.diff() == pd.Timedelta("3min"))       # same strike, previous bucket close
ob = ob[ob.n == 3]
atm_b = atm.groupby(atm.index.floor("3min")).first()                  # ATM at bucket start (bucket starts align)
atm_b.index = atm_b.index
rows = []
for opt, off in (("CE", -1), ("PE", 1)):
    k = (atm_b + off * step).rename("strike").reset_index().rename(columns={"ts": "bk"})
    k["opt"] = opt
    rows.append(k.merge(ob, on=["bk", "opt", "strike"]))
o = pd.concat(rows).merge(sp, left_on="bk", right_index=True)
cal = expiry_calendar(pd.DatetimeIndex(sorted(set(sp.index.normalize()))), sym)
exp = o.bk.dt.normalize().map(cal) + pd.Timedelta("15:30:00")
o["dte_days"] = (exp - o.bk).dt.total_seconds() / 86400
T = (o.dte_days / 365).clip(lower=1e-5)
sig = (o.iv0 / 100).clip(lower=0.01)
S, K = o.open, o.strike
d1 = (np.log(S / K) + 0.5 * sig ** 2 * T) / (sig * np.sqrt(T))
cp = np.where(o.opt == "CE", 1, -1)
o["delta"] = np.where(cp == 1, norm.cdf(d1), norm.cdf(d1) - 1)
o["gamma"] = norm.pdf(d1) / (S * sig * np.sqrt(T))
vega = S * norm.pdf(d1) * np.sqrt(T)                                    # per 1.00 vol
theta = -S * norm.pdf(d1) * sig / (2 * np.sqrt(T))                      # per year
dS = o.close - o.open
o["dP"] = o.c - o.o
o["part_dg"] = o.delta * dS + 0.5 * o.gamma * dS ** 2
o["part_vega"] = vega * (o.iv1 - o.iv0) / 100
o["part_theta"] = theta * (3 / (365 * 24 * 60))   # calendar-time theta over 3 min (tiny; overnight not in bucket)
o["resid"] = o.dP - o.part_dg - o.part_vega - o.part_theta
o["opt_body_pct"] = 100 * o.dP / o.o
o["dir_body_atr"] = o.body_atr * cp                                     # spot body toward this option
o["sym"] = sym
o.to_parquet(f"reports/opt_spot_3min_{sym}.parquet")
print(sym, len(o), "bucket-options; step", step)


