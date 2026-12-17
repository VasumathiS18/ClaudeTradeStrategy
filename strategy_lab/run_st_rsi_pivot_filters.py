"""Check suggested filters for the Supertrend + RSI70 + pivot R1 strategy (run_st_rsi_pivot.py).

The suggestions were mined from the 2023-01..2026-12 trades, so each one is scored on that window
(in-sample) AND on 2020-12..2022-12, which they were not drawn from (out-of-sample).
Filters are part of the entry condition, so with one trade a day (Re-Entry / Re-Execute off) the
first *qualifying* signal is taken, as the portal would do.

    python -m strategy_lab.run_st_rsi_pivot_filters --raw <raw dir>
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_lab.config import load_settings, root_path
from strategy_lab.data.expiry import SPECIAL_SESSIONS
from strategy_lab.engine.options_intraday import costs
from strategy_lab.run_st_rsi_pivot import LEGS, SLIP, TARGET_PREM, build_bars, lot_size, spot_trades

# name: (entry filters, option stop fraction or None, strike mode)
VARIANTS = {
    "BASE":            ([], None, "prem250"),
    "T 09:21-14:30":   (["t0921", "t1430"], None, "prem250"),
    "T 09:33-14:30":   (["t0933", "t1430"], None, "prem250"),
    "T 09:15-14:30":   (["t1430"], None, "prem250"),
    "R1 dist <=0.30%": (["r1near"], None, "prem250"),
    "RSI < 80":        (["rsi80"], None, "prem250"),
    "SL 25%":          ([], 0.25, "prem250"),
    "Strike 100 ITM":  ([], None, "itm100"),
    "ALL suggested":   (["t0921", "t1430", "r1near", "rsi80"], 0.25, "prem250"),
}
WINDOWS = {"IS 2023-26": ("2023-01-02", "2026-12-14"), "OOS 2020-22": ("2020-12-01", "2022-12-31")}


def masks(b: pd.DataFrame) -> dict:
    hm = b.index.strftime("%H:%M")
    return {"t0921": hm >= "09:21", "t0933": hm >= "09:33", "t1430": hm <= "14:30",
            "r1near": (b["close"] <= b["r1"] * 1.003).to_numpy(), "rsi80": (b["rsi"] < 80).to_numpy()}


def leg_trade(day: pd.DataFrame, tr: dict, opt: str, sgn: int, stop, strike_mode: str):
    side = day[day["opt"] == opt]
    now = side[side["ts"] == tr["t_sig"]]
    if now.empty:
        return None
    if strike_mode == "prem250":
        strike = float(now.loc[(now["open"] - TARGET_PREM).abs().idxmin(), "strike"])
    else:                                                    # ATM at the entry minute, 100 points ITM
        atm = now.loc[now["offset"] == 0, "strike"]
        if atm.empty:
            return None
        strike = float(atm.iloc[0]) + (-100 if opt == "CE" else 100)
    g = side[side["strike"] == strike].set_index("ts").sort_index()
    fi = g.index.searchsorted(tr["t_sig"])
    xi = min(g.index.searchsorted(tr["t_exit"]), len(g) - 1)
    if fi >= len(g):
        return None
    o, h, l = (g[c].to_numpy(float) for c in ("open", "high", "low"))
    e, px, why, xt = o[fi], o[xi], tr["why"], g.index[xi]
    if stop is not None and xi > fi:
        lvl = e * (1 - stop) if sgn > 0 else e * (1 + stop)
        hit = (l[fi:xi] <= lvl) if sgn > 0 else (h[fi:xi] >= lvl)
        if hit.any():
            k = fi + int(np.argmax(hit))
            px = min(o[k], lvl) if sgn > 0 else max(o[k], lvl)
            why, xt = "sl", g.index[k]
    return {"strike": strike, "fill_px": e, "exit_px": px, "why": why, "fill_time": g.index[fi], "exit_time": xt}


def _work(args):
    path, bars, variants = args
    panel = pd.read_parquet(path)
    res = []
    for d, day in panel.groupby(panel["ts"].dt.normalize()):
        b = bars[bars.index.normalize() == d]
        if d.date() in SPECIAL_SESSIONS or len(b) < 100:
            continue
        m = masks(b)
        rows = []
        for name, (flt, stop, sm) in variants.items():
            bb = b.copy()
            for f in flt:
                bb["entry"] = bb["entry"].to_numpy() & m[f]
            trs = spot_trades(bb)[:1]                            # first qualifying signal of the day
            for tr in trs:
                for leg, (opt, sgn) in LEGS.items():
                    x = leg_trade(day, tr, opt, sgn, stop, sm)
                    if x:
                        rows.append({**tr, **x, "variant": name, "leg": leg, "sgn": sgn})
        res.append((d, rows))
    return res


def run(bars: pd.DataFrame, raw: Path, start: pd.Timestamp, end: pd.Timestamp, chg: dict) -> pd.DataFrame:
    bars = bars[(bars.index >= start) & (bars.index < end + pd.Timedelta(days=1))]
    files = [f for f in sorted((raw / "options" / "NIFTY" / "WEEK1").glob("*.parquet"))
             if start - pd.Timedelta(days=4) <= pd.Timestamp(f.stem) <= end]
    jobs = [(f, bars[(bars.index >= pd.Timestamp(f.stem)) & (bars.index < pd.Timestamp(f.stem) + pd.Timedelta(days=5))],
             VARIANTS) for f in files]
    rows, seen = [], set()
    with ProcessPoolExecutor() as ex:
        for res in ex.map(_work, jobs, chunksize=4):
            for d, r in res:
                if d not in seen and start <= d <= end:
                    seen.add(d)
                    rows += r
    t = pd.DataFrame(rows)
    t["lot"] = t["date"].map(lot_size)
    t["pts"] = t["sgn"] * (t["exit_px"] - t["fill_px"])
    buy = np.where(t["sgn"] > 0, t["fill_px"], t["exit_px"])
    sell = np.where(t["sgn"] > 0, t["exit_px"], t["fill_px"])
    t["net_rs"] = (t["pts"] - 2 * SLIP) * t["lot"] - [costs(bp, sp, q, chg) for bp, sp, q in zip(buy, sell, t["lot"])]
    return t


def stats(t: pd.DataFrame) -> dict:
    x = t.sort_values("fill_time")["net_rs"]
    eq = x.cumsum()
    w, lo = x[x > 0].sum(), -x[x <= 0].sum()
    yr = t.groupby(t["date"].dt.year)["net_rs"].sum()
    return {"trades": len(t), "win%": 100 * (x > 0).mean(), "PF": w / lo if lo else np.nan,
            "net_rs": x.sum(), "per_trade": x.mean(), "max_dd": float((eq.cummax().clip(lower=0) - eq).max()),
            "worst_trade": x.min(), "neg_years": int((yr < 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None)
    a = ap.parse_args()
    settings = load_settings()
    chg = settings["options"]["charges"]
    raw = root_path(settings["paths"]["raw_dir"]) if a.raw is None else Path(a.raw)
    bars = build_bars(pd.read_parquet(root_path("strategy_lab/data/derived/intraday_regime_NIFTY.parquet")), 70)
    out = root_path("reports") / "st_rsi_pivot_NIFTY"
    out.mkdir(parents=True, exist_ok=True)
    allt = []
    for wname, (s, e) in WINDOWS.items():
        t = run(bars, raw, pd.Timestamp(s), pd.Timestamp(e), chg).assign(window=wname)
        allt.append(t)
    t = pd.concat(allt, ignore_index=True)
    t.to_csv(out / "filters_trades.csv", index=False)
    s = pd.DataFrame([{"leg": l, "variant": v, "window": w, **stats(g)}
                      for (l, v, w), g in t.groupby(["leg", "variant", "window"], sort=False)])
    order = {v: i for i, v in enumerate(VARIANTS)}
    s = s.sort_values(["leg", "variant", "window"], key=lambda c: c.map(order) if c.name == "variant" else c)
    s.to_csv(out / "filters_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    for leg in LEGS:
        print(f"\n=== {leg}  (net of costs, 1 lot, historical lot size, first qualifying signal per day)")
        w = s[s["leg"] == leg].pivot_table(index="variant", columns="window",
                                           values=["trades", "PF", "net_rs", "max_dd", "worst_trade"], sort=False)
        print(w.reindex(VARIANTS.keys()).round(2).to_string())


if __name__ == "__main__":
    main()
