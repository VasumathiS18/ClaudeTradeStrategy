"""Supertrend + RSI + pivot R1 (user's corrected Quantman setup, 2026-12-17), NIFTY 3-min.

    Indicators   Supertrend(10, 2), RSI(14) on 3-min spot (continuous across sessions); daily
                 traditional pivot R1 = 2P - L_prev, P = (H + L + C)_prev / 3 from the previous session.
                 Bollinger Bands declared but unused.
    Entry        Close > Supertrend AND RSI > 70 AND Close > R1  (on the 3-min candle close)
    Exit         Close < Supertrend, or the 15:15 square-off. No stop loss / take profit.
    Legs         BUY_CE  buy 1 lot current-week CE, premium nearest 250 at the entry minute
                 SELL_PE sell 1 lot current-week PE, premium nearest 250 at the entry minute
    Orders       at the 1-min open at the signal candle's close time (= next candle's open).
    Per day      ONCE (Re-Entry / Re-Execute unticked: first signal of the day only) or MULTI.
    Lot          historical NIFTY lot (approx.: 75 to 2021-06, 50 to 2024-11-19, 75 to 2025-12-29, then 65).

    python -m strategy_lab.run_st_rsi_pivot --raw <raw dir> [--start 2023-01-02 --end 2026-12-14]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_lab.config import load_settings, root_path
from strategy_lab.data.expiry import SPECIAL_SESSIONS
from strategy_lab.engine.options_intraday import costs
from strategy_lab.indicators.core import rsi
from strategy_lab.indicators.trend import supertrend

LAST_ENTRY, SQUARE_OFF, TARGET_PREM, SLIP = "15:00", "15:15", 250.0, 0.5
ONE_MIN = pd.Timedelta(minutes=1)
LEGS = {"BUY_CE": ("CE", 1), "SELL_PE": ("PE", -1)}


def lot_size(d: pd.Timestamp) -> int:
    return 75 if d < pd.Timestamp("2021-07-01") else 50 if d < pd.Timestamp("2024-11-20") else \
        75 if d < pd.Timestamp("2025-12-30") else 65


def build_bars(reg: pd.DataFrame, rsi_min: float, use_r1: bool = True) -> pd.DataFrame:
    b = reg[["open", "high", "low", "close"]].copy()
    b = b.join(supertrend(b, 10, 2.0)).assign(rsi=rsi(b["close"], 14))
    day = b.groupby(b.index.normalize()).agg(H=("high", "max"), L=("low", "min"), C=("close", "last"))
    p = (day["H"] + day["L"] + day["C"]) / 3
    r1 = (2 * p - day["L"]).shift(1)                       # from the previous session
    b["r1"] = r1.reindex(b.index.normalize()).to_numpy()
    b["entry"] = (b["close"] > b["st_line"]) & (b["rsi"] > rsi_min) & ((b["close"] > b["r1"]) if use_r1 else True)
    b["exit"] = b["close"] < b["st_line"]
    return b


def spot_trades(b: pd.DataFrame) -> list[dict]:
    ent, ex, o = b["entry"].to_numpy(), b["exit"].to_numpy(), b["open"].to_numpy(float)
    t = b.index
    d = t[0].normalize()
    last_e, sq = d + pd.Timedelta(LAST_ENTRY + ":00"), d + pd.Timedelta(SQUARE_OFF + ":00")
    out, i, n = [], 0, len(t)
    while i < n - 1 and t[i] <= last_e:
        if not ent[i]:
            i += 1
            continue
        j = i + 1
        while j < n - 1 and not ex[j] and t[j] < sq:
            j += 1
        tx = min(t[j], sq)
        jx = min(int(np.searchsorted(t, tx)) + 1 if tx < sq else int(np.searchsorted(t, sq + 3 * ONE_MIN)), n - 1)
        out.append({"date": d, "t_sig": t[i], "t_exit": tx, "spot_in": o[i + 1], "spot_out": o[jx],
                    "rsi_in": b["rsi"].iloc[i], "r1": b["r1"].iloc[i], "why": "st" if tx < sq else "sq"})
        i = j + 1
    return out


def _work(args):
    path, bars = args
    panel = pd.read_parquet(path)
    res = []
    for d, day in panel.groupby(panel["ts"].dt.normalize()):
        b = bars[bars.index.normalize() == d]
        if d.date() in SPECIAL_SESSIONS or len(b) < 100:
            continue
        rows = []
        for k, tr in enumerate(spot_trades(b)):
            for leg, (opt, sgn) in LEGS.items():
                side = day[day["opt"] == opt]
                now = side[side["ts"] == tr["t_sig"]]
                if now.empty:
                    continue
                strike = float(now.loc[(now["open"] - TARGET_PREM).abs().idxmin(), "strike"])
                g = side[side["strike"] == strike].set_index("ts").sort_index()
                fi = g.index.searchsorted(tr["t_sig"])
                xi = min(g.index.searchsorted(tr["t_exit"]), len(g) - 1)
                if fi >= len(g):
                    continue
                rows.append({**tr, "n_day": k, "leg": leg, "strike": strike, "moneyness": strike - tr["spot_in"],
                             "fill_time": g.index[fi], "fill_px": g["open"].iloc[fi],
                             "exit_time": g.index[xi], "exit_px": g["open"].iloc[xi], "sgn": sgn})
        res.append((d, rows))
    return res


def stats(t: pd.DataFrame, col: str) -> dict:
    x = t.sort_values("fill_time")[col]
    eq = x.cumsum()
    w, lo = x[x > 0].sum(), -x[x <= 0].sum()
    return {"trades": len(t), "win_%": 100 * (x > 0).mean(), "avg_win": x[x > 0].mean(), "avg_loss": x[x <= 0].mean(),
            "PF": w / lo if lo else np.nan, "total": x.sum(), "max_dd": float((eq.cummax().clip(lower=0) - eq).max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-01-02")
    ap.add_argument("--end", default="2026-12-14")
    ap.add_argument("--rsi", type=float, default=70)
    ap.add_argument("--raw", default=None)
    ap.add_argument("--no-r1", action="store_true", help="drop the Close > R1 condition (ablation)")
    a = ap.parse_args()
    settings = load_settings()
    chg = settings["options"]["charges"]
    raw = root_path(settings["paths"]["raw_dir"]) if a.raw is None else Path(a.raw)
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)

    bars = build_bars(pd.read_parquet(root_path("strategy_lab/data/derived/intraday_regime_NIFTY.parquet")), a.rsi, not a.no_r1)
    bars = bars[(bars.index >= start) & (bars.index < end + pd.Timedelta(days=1))]
    files = [f for f in sorted((raw / "options" / "NIFTY" / "WEEK1").glob("*.parquet"))
             if start - pd.Timedelta(days=4) <= pd.Timestamp(f.stem) <= end]
    jobs = [(f, bars[(bars.index >= pd.Timestamp(f.stem)) & (bars.index < pd.Timestamp(f.stem) + pd.Timedelta(days=5))])
            for f in files]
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
    t["gross_rs"] = t["pts"] * t["lot"]
    buy = np.where(t["sgn"] > 0, t["fill_px"], t["exit_px"])
    sell = np.where(t["sgn"] > 0, t["exit_px"], t["fill_px"])
    t["net_rs"] = (t["pts"] - 2 * SLIP) * t["lot"] - [costs(bp, sp, q, chg) for bp, sp, q in zip(buy, sell, t["lot"])]
    t["net65_rs"] = (t["pts"] - 2 * SLIP) * 65 - [costs(bp, sp, 65, chg) for bp, sp in zip(buy, sell)]
    t["year"] = t["date"].dt.year
    t["mode"] = "MULTI"
    t = pd.concat([t[t["n_day"] == 0].assign(mode="ONCE"), t], ignore_index=True)

    out = root_path("reports") / "st_rsi_pivot_NIFTY"
    out.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out / f"trades_{a.start}_{a.end}_rsi{int(a.rsi)}{'_noR1' if a.no_r1 else ''}.parquet")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"{len(seen)} days {a.start} -> {a.end}, RSI > {a.rsi:g}; signal days: {t.loc[t['mode'] == 'ONCE', 'date'].nunique()}")
    print(f"Strike picked (premium ~250): median strike - spot  CE {t.loc[t.leg == 'BUY_CE', 'moneyness'].median():.0f}, "
          f"PE {t.loc[t.leg == 'SELL_PE', 'moneyness'].median():.0f};  NIFTY pts/trade avg "
          f"{(t['spot_out'] - t['spot_in'])[t['mode'] == 'ONCE'].mean():.1f}")
    for col, label in (("gross_rs", "GROSS Rs (historical lot, no costs/slippage - closest to a portal default)"),
                       ("net_rs", "NET Rs (historical lot, charges + 0.5 pt slippage per side)")):
        s = pd.DataFrame([{"mode": m, "leg": l, **stats(g, col)} for (m, l), g in t.groupby(["mode", "leg"])])
        print(f"\n{label}")
        print(s.round(1).to_string(index=False))
    print("\nNET Rs by year")
    print(t.pivot_table(index=["mode", "leg"], columns="year", values="net_rs", aggfunc="sum").round(0).to_string())
    print("\nONCE, by exit reason: trades / avg NET Rs")
    print(t[t["mode"] == "ONCE"].groupby(["leg", "why"])["net_rs"].agg(["size", "mean", "sum"]).round(0).to_string())


if __name__ == "__main__":
    main()
