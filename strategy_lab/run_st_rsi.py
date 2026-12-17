"""Supertrend + RSI strategy (user's strategy-builder screenshot, 2026-12-17), NIFTY 3-min, long only.

    Indicators   Supertrend(10, 2), RSI(14) on 3-min spot candles (continuous across sessions).
                 Pivot points and Bollinger Bands are declared in the screenshot but used by no condition.
    Entry        RSI > Close AND Close > Supertrend  (as written: never true on an index, RSI is 0-100)
                 -> tested as RSI > level, level in LEVELS (None = Supertrend only, a baseline).
    Exit         Close < Supertrend, or the 15:15 square-off.
    Timing       conditions on the candle close; orders at the next candle's open. New entries only on
                 candles closing <= 15:00. Flat -> enter whenever the entry condition is true.
    Option       ITM-1 weekly CE (strike from ATM at the entry minute), bought at the 1-min open at the
                 entry time, sold at the 1-min open at the spot exit time. Variant STOP20 adds the user's
                 usual 20% premium stop (no re-entry in the same Supertrend leg after a stop).

    python -m strategy_lab.run_st_rsi [--start 2020-12-01 --end 2026-12-14 --raw <raw dir>]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from strategy_lab.config import load_settings, root_path
from strategy_lab.data.expiry import SPECIAL_SESSIONS
from strategy_lab.engine.option_trade import simulate, size_and_cost
from strategy_lab.indicators.core import rsi
from strategy_lab.indicators.trend import supertrend

LEVELS = [None, 50, 60]
EXITS = {"AS_WRITTEN": 1.0, "STOP20": 0.20}       # premium stop fraction (1.0 = none)
LAST_ENTRY, SQUARE_OFF = "15:00", "15:15"
ONE_MIN = pd.Timedelta(minutes=1)
SLIP, LOT, DEPLOY = 0.5, 65, 25_000


def spot_trades(b: pd.DataFrame, level) -> list[dict]:
    """One session of 3-min bars (labelled by close) -> spot trades under the rule."""
    c, st, r, o = (b[k].to_numpy(float) for k in ("close", "st_line", "rsi", "open"))
    t = b.index
    d = t[0].normalize()
    last_e, sq = d + pd.Timedelta(LAST_ENTRY + ":00"), d + pd.Timedelta(SQUARE_OFF + ":00")
    ent = (c > st) & (True if level is None else r > level)
    out, i, n = [], 0, len(c)
    while i < n - 1:
        if t[i] > last_e:
            break
        if not ent[i]:
            i += 1
            continue
        j = i + 1
        while j < n - 1 and not (c[j] < st[j]) and t[j] < sq:
            j += 1
        # exit order at candle j's close (or square-off at 15:15 = open of the candle closing 15:18)
        tx = min(t[j], sq)
        jx = int(np.searchsorted(t, tx)) + 1 if tx < sq else int(np.searchsorted(t, sq + 3 * ONE_MIN))
        jx = min(jx, n - 1)
        out.append({"date": d, "t_sig": t[i], "t_exit": tx, "spot_in": o[i + 1], "spot_out": o[jx],
                    "rsi_in": r[i], "why": "st" if tx < sq else "sq"})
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
        step = float(np.median(np.diff(np.sort(day["strike"].unique()))))
        atm = day[(day["offset"] == 0) & (day["opt"] == "CE")].groupby("ts")["strike"].last().sort_index()
        ce = {k: g.set_index("ts").sort_index() for k, g in day[day["opt"] == "CE"].groupby("strike")}
        rows = []
        for lv in LEVELS:
            for tr in spot_trades(b, lv):
                a = atm.asof(tr["t_sig"] - ONE_MIN)
                g = ce.get(a - step) if np.isfinite(a) else None
                if g is None:
                    continue
                ts = g.index.to_numpy()
                o, h, l = (g[x].to_numpy(float) for x in ("open", "high", "low"))
                fi = int(np.searchsorted(ts, np.datetime64(tr["t_sig"])))
                if fi >= len(ts):
                    continue
                e = o[fi] + SLIP
                for ex, sp in EXITS.items():
                    x = simulate(o, h, l, ts, fi, e, sp, None, np.datetime64(tr["t_exit"]), [])
                    rows.append({**tr, "level": "ST only" if lv is None else f"RSI>{lv}", "exit": ex,
                                 "strike": a - step, "fill_time": pd.Timestamp(ts[fi]), "fill_px": e,
                                 "exit_time": pd.Timestamp(ts[x["xi"]]), "exit_px": x["px"] - SLIP,
                                 "reason": x["reason"]})
        res.append((d, rows))
    return res


def summary(t: pd.DataFrame, days: int) -> dict:
    ret = t["net"] / (t["fill_px"] * t["qty"]) * 100
    w, lo = t.loc[t["net"] > 0, "net"].sum(), -t.loc[t["net"] <= 0, "net"].sum()
    eq = t.sort_values("fill_time")["net"].cumsum()
    spot = t["spot_out"] - t["spot_in"]
    return {"trades": len(t), "per_day": len(t) / days, "win_%": 100 * (t["net"] > 0).mean(),
            "spot_pts_avg": spot.mean(), "spot_win_%": 100 * (spot > 0).mean(),
            "opt_ret_%_avg": ret.mean(), "avg_win_rs": t.loc[t["net"] > 0, "net"].mean(),
            "avg_loss_rs": t.loc[t["net"] <= 0, "net"].mean(), "PF": w / lo if lo else np.nan,
            "cost_rs": t["cost"].sum(), "net_rs": t["net"].sum(),
            "max_dd_rs": float((eq.cummax().clip(lower=0) - eq).max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2020-12-01")
    ap.add_argument("--end", default="2026-12-14")
    ap.add_argument("--raw", default=None, help="raw data dir (default: settings paths.raw_dir)")
    a = ap.parse_args()
    settings = load_settings()
    chg = settings["options"]["charges"]
    raw = root_path(settings["paths"]["raw_dir"]) if a.raw is None else __import__("pathlib").Path(a.raw)
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)

    reg = pd.read_parquet(root_path("strategy_lab/data/derived/intraday_regime_NIFTY.parquet"))
    bars = reg[["open", "high", "low", "close"]].copy()
    bars = bars.join(supertrend(bars, 10, 2.0)).assign(rsi=rsi(bars["close"], 14))
    lit = int((bars["rsi"] > bars["close"]).sum())
    print(f"As written (RSI > Close): {lit} of {len(bars)} 3-min candles qualify "
          f"(close range {bars['close'].min():.0f}-{bars['close'].max():.0f}, RSI 0-100)")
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
    t = size_and_cost(pd.DataFrame(rows), DEPLOY, LOT, chg, 0.20)
    t["year"] = t["date"].dt.year
    out = root_path("reports") / "st_rsi_NIFTY"
    out.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out / "trades.parquet")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    n = len(seen)
    s = pd.DataFrame([{"level": k[0], "exit": k[1], **summary(g, n)} for k, g in t.groupby(["level", "exit"])])
    print(f"\n{n} trading days {a.start} -> {a.end}; ITM-1 weekly CE, Rs {DEPLOY:,} per trade, lot {LOT}, costs + 0.5 pt slippage/side")
    print(s.round(2).to_string(index=False))
    print("\nNet Rs by year")
    print(t.pivot_table(index=["level", "exit"], columns="year", values="net", aggfunc="sum").round(0).to_string())
    print("\nSpot points per trade by year (avg)")
    t["spot_pts"] = t["spot_out"] - t["spot_in"]
    print(t[t["exit"] == "AS_WRITTEN"].pivot_table(index="level", columns="year", values="spot_pts", aggfunc="mean").round(1).to_string())
    print("\nAS_WRITTEN by entry hour: trades / avg option ret % / net Rs")
    t["hour"] = t["fill_time"].dt.hour
    aw = t[t["exit"] == "AS_WRITTEN"]
    print(aw.assign(ret=aw["net"] / (aw["fill_px"] * aw["qty"]) * 100)
          .groupby(["level", "hour"]).agg(n=("net", "size"), ret=("ret", "mean"), net=("net", "sum")).round(1)
          .unstack("level").to_string())
    s.to_csv(out / "summary.csv", index=False)
    print(f"\nTrades: {out / 'trades.parquet'}")


if __name__ == "__main__":
    main()
