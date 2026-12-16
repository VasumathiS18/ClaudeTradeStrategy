"""Does the option chart say something the spot chart does not?

    python -m strategy_lab.opt_spot_lead            # NIFTY and SENSEX, 2026

Per 3-min candle (09:18-15:12), ATM strike fixed at the candle start, CE and PE of that same strike:
  resid_atr   (change of CE - PE) - change of spot, close to close, in ATR. CE - PE of one strike moves
              one-for-one with the forward, so this is the part of the option move the spot did not make.
  opt_clv     where the options closed in their candle: mean of CE close-location and (1 - PE close-location),
              1 = calls closed at the high and puts at the low (bullish options candle)
  clv_gap     opt_clv - spot close-location (options candle more bullish than the spot candle)
  disagree    spot candle red/doji but CE green and PE red (options say up), or the mirror
Then: spot move over the next 3 / 6 / 15 min after the candle close, in ATR.
Writes reports/opt_spot_lead.parquet and prints correlations and quintiles by symbol and half.
"""
import numpy as np
import pandas as pd

from strategy_lab.data.fetch import load_intraday
from strategy_lab.data.options_fetch import load_panel

START, END = "2026-01-01", "2026-12-16"
HORIZONS = (3, 6, 15)


def clv(c, h, l):
    r = h - l
    return np.where(r > 0, (c - l) / r.where(r > 0, 1), 0.5)


def build(sym: str) -> pd.DataFrame:
    s = load_intraday(sym, refresh=False)
    s = s[(s.index >= START) & (s.index < END)]
    s = s[(s.index.time >= pd.Timestamp("09:15").time()) & (s.index.time < pd.Timestamp("15:30").time())]
    sp = s.groupby(s.index.floor("3min")).agg(open=("open", "first"), high=("high", "max"),
                                              low=("low", "min"), close=("close", "last"))
    day = sp.index.normalize()
    pc = sp.close.groupby(day).shift()
    tr = pd.concat([sp.high - sp.low, (sp.high - pc).abs(), (sp.low - pc).abs()], axis=1).max(axis=1)
    sp["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean().shift()
    sp["pclose"] = pc
    for h in HORIZONS:            # spot close h minutes after the candle close (candle close = minute bk+2)
        sp[f"fwd{h}"] = s.close.reindex(sp.index + pd.Timedelta(minutes=2 + h)).to_numpy()

    p = load_panel(sym, "2025-12-28", END)
    p = p[(p.ts >= START) & (p.ts < END)].drop_duplicates(["ts", "opt", "strike"])
    p["bk"] = p.ts.dt.floor("3min")
    ob = p.groupby(["bk", "opt", "strike"]).agg(o=("open", "first"), h=("high", "max"), l=("low", "min"),
                                                 c=("close", "last"), n=("close", "size")).reset_index()
    ob = ob.sort_values("bk")
    g = ob.groupby(["opt", "strike", ob.bk.dt.normalize()])
    ob["pc"] = g.c.shift().where(g.bk.diff() == pd.Timedelta("3min"))
    ob = ob[ob.n == 3]
    atm = p[(p.offset == 0) & (p.opt == "CE")].groupby("ts").strike.last()
    atm = atm.groupby(atm.index.floor("3min")).first().rename("strike").reset_index().rename(columns={"ts": "bk"})
    w = atm
    for opt in ("CE", "PE"):
        x = ob[ob.opt == opt].drop(columns=["opt", "n"]).add_suffix("_" + opt).rename(
            columns={f"bk_{opt}": "bk", f"strike_{opt}": "strike"})
        w = w.merge(x, on=["bk", "strike"])
    d = w.merge(sp, left_on="bk", right_index=True).dropna(subset=["atr", "pclose", "pc_CE", "pc_PE"])
    t = d.bk.dt.strftime("%H:%M")
    d = d[(t >= "09:18") & (t <= "15:09")].copy()
    d["spot_atr"] = (d.close - d.pclose) / d.atr
    d["resid_atr"] = ((d.c_CE - d.pc_CE) - (d.c_PE - d.pc_PE) - (d.close - d.pclose)) / d.atr
    d["spot_clv"] = clv(d.close, d.high, d.low)
    d["opt_clv"] = (clv(d.c_CE, d.h_CE, d.l_CE) + 1 - clv(d.c_PE, d.h_PE, d.l_PE)) / 2
    d["clv_gap"] = d.opt_clv - d.spot_clv
    spot_body = (d.close - d.open) / d.atr
    up_opt = (d.c_CE > d.o_CE) & (d.c_PE < d.o_PE)
    dn_opt = (d.c_CE < d.o_CE) & (d.c_PE > d.o_PE)
    d["disagree"] = np.select([up_opt & (spot_body <= 0.1), dn_opt & (spot_body >= -0.1)], [1, -1], 0)
    for h in HORIZONS:
        d[f"spot_fwd{h}_atr"] = (d[f"fwd{h}"] - d.close) / d.atr
    d["sym"] = sym
    d["half"] = np.where(d.bk < "2026-07-01", "H1", "H2")
    return d


def main() -> None:
    d = pd.concat([build(s) for s in ("NIFTY", "SENSEX")], ignore_index=True)
    d.to_parquet("reports/opt_spot_lead.parquet")
    pd.set_option("display.width", 250)
    fw = [f"spot_fwd{h}_atr" for h in HORIZONS]
    print(f"{len(d)} candles\n\nCorrelation with the spot move AFTER the candle (same-candle spot move for reference):")
    rows = []
    for (s, h), g in d.groupby(["sym", "half"]):
        r = {"sym": s, "half": h, "n": len(g)}
        for f in ("spot_atr", "resid_atr", "clv_gap"):
            for hz, x in zip(HORIZONS, fw):
                r[f"{f}->{hz}m"] = round(g[f].corr(g[x]), 3)
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    for f in ("resid_atr", "clv_gap"):
        q = pd.qcut(d[f], 5)
        print(f"\n{f} quintiles: mean spot move next 6 / 15 min in ATR, by symbol & half")
        t6 = d.groupby([q, "sym", "half"], observed=True)["spot_fwd6_atr"].mean().unstack(["sym", "half"]).round(3)
        t6.columns = [f"{a[:3]}_{b}" for a, b in t6.columns]
        t6["all_15m"] = d.groupby(q, observed=True)["spot_fwd15_atr"].mean().round(3)
        print(t6.to_string())
    print("\nOptions disagree with the spot candle (spot red/doji but CE green & PE red = +1; mirror = -1):")
    sgn = d.disagree.replace(0, np.nan)
    for (s, h), g in d.groupby(["sym", "half"]):
        x = g[g.disagree != 0]
        m = (x[fw].mul(x.disagree, axis=0))
        print(f"  {s} {h}: {len(x)} candles ({len(x)/len(g):.0%}); spot then moves the options' way "
              f"{', '.join(f'{h_}m {m[c].mean():+.3f} ATR ({(m[c] > 0).mean():.0%})' for h_, c in zip(HORIZONS, fw))}")


if __name__ == "__main__":
    main()

