"""Strategy 3 backtest: intraday Darvas box + trend regime (engine/darvas.py), ITM-1 weekly CE or PE.

    python -m strategy_lab.run_darvas                                   # last year
    python -m strategy_lab.run_darvas --start 2020-12-01 --end 2026-12-14
Needs data/derived/intraday_regime_{symbol}.parquet (python -m strategy_lab.run_intraday_regime).
Writes reports/darvas_{symbol}_{ts}/: trades.parquet, summary.csv, robustness.csv, by_regime.csv,
tp_reach.csv and the CE vs PE report for the best variant.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from strategy_lab.analytics.report import write_report
from strategy_lab.config import CONFIG_DIR, load_settings, root_path
from strategy_lab.data.expiry import SPECIAL_SESSIONS
from strategy_lab.engine.darvas import candidates
from strategy_lab.engine.option_trade import select, size_and_cost
from strategy_lab.data.fetch import load_intraday
from strategy_lab.indicators.core import rsi
from strategy_lab.regimes.intraday import classify, clean_spot, to_3min
from strategy_lab.run_options_strategy import day_tags

KEYS = ("box", "mode", "filter", "exit")


def _work(args):
    path, bars, cfg, start, end = args
    panel = pd.read_parquet(path)
    out = []
    for d, day in panel.groupby(panel["ts"].dt.normalize()):
        if d.date() in SPECIAL_SESSIONS or not (start <= d <= end):
            continue
        b = bars[bars.index.normalize() == d]
        if len(b) < 100:
            continue
        try:
            out.append((d, candidates(b, day, cfg)))
        except Exception as e:
            print(f"  skip {d.date()}: {e!r}", flush=True)
    return out


def load_bars(symbol: str, start: pd.Timestamp, end: pd.Timestamp, raw) -> pd.DataFrame:
    """3-min spot bars with natr and trend_regime: the cached regime file when it covers the window,
    else built from 1-min spot (trend / vol only; ATR, EMAs warm up from 60 days earlier)."""
    path = raw.parent / "derived" / f"intraday_regime_{symbol}.parquet"
    if path.exists():
        reg = pd.read_parquet(path)
        if reg.index.min() <= start and reg.index.max() >= end:
            return reg
    s = load_intraday(symbol, refresh=False)
    days = pd.DatetimeIndex(sorted(set(s.index.normalize())))
    days = days[(days >= start - pd.Timedelta(days=60)) & (days <= end + pd.Timedelta(days=1))
                & (days.dayofweek < 5) & ~days.isin(pd.DatetimeIndex(list(SPECIAL_SESSIONS)))]
    return classify(to_3min(clean_spot(s, days)))


def add_half_exits(cand: pd.DataFrame, halves: dict) -> pd.DataFrame:
    """Half the position exits like leg A, half like leg B (same entry). Exit time = the later leg,
    exit price = mean of the two (costs then use one round trip: a slight underestimate)."""
    k = ["date", "box", "mode", "brk_no", "t_sig"]
    out = [cand]
    for name, (la, lb) in halves.items():
        a = cand[cand["exit"] == la].set_index(k)
        b = cand[cand["exit"] == lb].set_index(k)[["exit_px", "exit_time", "reason"]]
        j = a.join(b, rsuffix="_b", how="inner")
        out.append(j.assign(exit=name, exit_px=(j["exit_px"] + j["exit_px_b"]) / 2,
                            exit_time=np.maximum(j["exit_time"], j["exit_time_b"]),
                            reason=j["reason"] + "+" + j["reason_b"]).reset_index()[cand.columns])
    return pd.concat(out, ignore_index=True)


def _streak(x: np.ndarray) -> int:
    best = cur = 0
    for v in x:
        cur = cur + 1 if v <= 0 else 0
        best = max(best, cur)
    return best


def row(t: pd.DataFrame, mid: pd.Timestamp) -> dict:
    t = t.sort_values("fill_time")
    ret = t["net"] / (t["fill_px"] * t["qty"]) * 100          # % of premium paid, after costs
    wins, losses = t.loc[t["net"] > 0, "net"].sum(), -t.loc[t["net"] <= 0, "net"].sum()
    eq = t["net"].cumsum()
    h1, h2 = t[t["date"] < mid], t[t["date"] >= mid]
    return {"trades": len(t), "CE": int((t["opt"] == "CE").sum()), "PE": int((t["opt"] == "PE").sum()),
            "target_%": 100 * (t["reason"] == "target").mean(), "stop_%": 100 * (t["reason"] == "stop").mean(),
            "time_%": 100 * t["reason"].isin(["time", "data_end"]).mean(),
            "win_%": 100 * (t["net"] > 0).mean(), "avg_ret_%": ret.mean(), "avg_rs": t["net"].mean(),
            "avg_R": t["R_net"].mean(), "PF": wins / losses if losses else np.nan,
            "max_consec_loss": _streak(t["net"].to_numpy()),
            "best_%": ret.max(), "worst_%": ret.min(), "best_rs": t["net"].max(), "worst_rs": t["net"].min(),
            "net_rs": t["net"].sum(), "max_dd_rs": float((eq.cummax().clip(lower=0) - eq).max()),
            "avg_R_H1": h1["R_net"].mean(), "avg_R_H2": h2["R_net"].mean(),
            "avg_R_CE": t.loc[t["opt"] == "CE", "R_net"].mean(), "avg_R_PE": t.loc[t["opt"] == "PE", "R_net"].mean()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NIFTY")
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--end", default="2026-12-14")
    ap.add_argument("--filters", default=None, help="comma list of filter names from darvas.yaml")
    ap.add_argument("--modes", default=None, help="comma list, e.g. CTONLY,CTONLY_C1 (default: all in yaml)")
    ap.add_argument("--capital", type=float, default=100_000, help="account size for the % report")
    a = ap.parse_args()

    settings = load_settings()
    cfg = yaml.safe_load(open(CONFIG_DIR / "darvas.yaml", encoding="utf-8"))
    p = cfg["params"]
    if a.modes:
        cfg["variants"]["modes"] = a.modes.split(",")
    if a.filters:
        cfg["variants"]["filters"] = {k: v for k, v in cfg["variants"]["filters"].items() if k in a.filters.split(",")}
    chg = settings["options"]["charges"]
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)
    mid = pd.Timestamp(f"{start.year}-07-01") if start.year == end.year else start + (end - start) / 2
    raw = root_path(settings["paths"]["raw_dir"])
    p["lot_size"] = settings["options"]["underlyings"][a.symbol]["lot_size"]
    if isinstance(p["slippage_pts"], dict):
        p["slippage_pts"] = p["slippage_pts"][a.symbol]
    reg = load_bars(a.symbol, start, end, raw)
    bars = reg[["open", "high", "low", "close", "trend_regime"]].assign(
        atr=reg["natr"] * reg["close"] / 100, ema=reg["close"].ewm(span=20, adjust=False).mean(),
        rsi=rsi(reg["close"], 14),
        **{f"ema_{n}": reg["close"].ewm(span=n, adjust=False).mean() for n in (5, 9, 13, 20, 21, 34, 50)})
    bars = bars[(bars.index >= start) & (bars.index < end + pd.Timedelta(days=1))]
    files = [f for f in sorted((raw / "options" / a.symbol / "WEEK1").glob("*.parquet"))
             if start - pd.Timedelta(days=4) <= pd.Timestamp(f.stem) <= end]
    jobs = []
    for f in files:
        f0 = pd.Timestamp(f.stem)
        jobs.append((f, bars[(bars.index >= f0) & (bars.index < f0 + pd.Timedelta(days=5))], cfg, start, end))
    print(f"{a.symbol}: {len(files)} panel files, {a.start} -> {a.end}", flush=True)

    parts, seen = [], set()
    with ProcessPoolExecutor() as ex:
        for res in ex.map(_work, jobs, chunksize=4):
            for d, c in res:
                if d not in seen:
                    seen.add(d)
                    parts.append(c)
    cand = pd.concat([c for c in parts if not c.empty], ignore_index=True)
    cand = add_half_exits(cand, cfg["variants"].get("half_exits", {}))
    filters = cfg["variants"].get("filters", {"none": "box_bars >= 0"})
    sel = []
    for fname, expr in filters.items():
        cf = cand[cand.eval(expr).to_numpy(bool)].assign(filter=fname)
        if cfg["variants"].get("union_box"):            # a signal from any box setting, once
            cf = pd.concat([cf, cf.sort_values("box").drop_duplicates(["date", "mode", "t_sig", "opt", "exit"])
                            .assign(box="ANY")], ignore_index=True)
        sel.append(select(cf, None, p["max_trades_per_day"], KEYS))
    t = size_and_cost(pd.concat(sel, ignore_index=True), p["capital"], p["lot_size"], chg, p["stop_pct"])
    t["expiry_day"] = t["date"].map(day_tags(a.symbol)["expiry_day"]).fillna(False).astype(bool)

    summ = pd.DataFrame([{**dict(zip(KEYS, k)), **row(g, mid)} for k, g in t.groupby(list(KEYS), sort=False)])
    # robustness: does a mode / exit hold up across all 6 box settings, not just the best one?
    rob = (summ.groupby(["mode", "filter", "exit"], sort=False)
           .agg(boxes=("box", "size"), median_trades=("trades", "median"), median_avg_R=("avg_R", "median"),
                worst_avg_R=("avg_R", "min"), best_avg_R=("avg_R", "max"), boxes_PF_gt_1=("PF", lambda x: int((x > 1).sum())),
                median_net_rs=("net_rs", "median"), median_R_H1=("avg_R_H1", "median"), median_R_H2=("avg_R_H2", "median"))
           .reset_index())
    # each breakout by regime relation x entry timing (immediate vs confirmed), before the trading state
    diag = cand[cand["mode"].isin(["ALL", "ALL_C1", "ALL_C2", "CTONLY", "CTONLY_C1", "CTONLY_C2"])].copy()
    diag["filter"] = "none"
    diag = size_and_cost(diag, p["capital"], p["lot_size"], chg, p["stop_pct"])
    by_reg = (diag.groupby(["exit", "box", "mode", "rel"])["R_net"].agg(["size", "mean"]).round(3)
              .unstack("rel"))
    hold = t[t["exit"].str.startswith("HOLD")]
    reach = (hold.groupby(["mode"])["reach"].value_counts(normalize=True).mul(100).unstack().fillna(0).round(1))
    reach.columns = [f"max +{int(c * 100)}%" if c else "< +30%" for c in reach.columns]

    out = root_path(settings["paths"]["reports_dir"]) / f"darvas_{a.symbol}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out / "trades.parquet")
    cand.drop_duplicates(["date", "box", "brk_no"]).drop(columns=["mode", "exit", "t_sig", "strike", "fill_time",
                                                                   "fill_px", "exit_time", "exit_px", "reason", "reach"]
                                                          ).to_csv(out / "breakouts.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    rob.to_csv(out / "robustness.csv", index=False)
    by_reg.to_csv(out / "by_regime.csv")
    reach.to_csv(out / "tp_reach.csv")
    best = summ.sort_values("net_rs", ascending=False).iloc[0]
    bt = t[(t["box"] == best["box"]) & (t["mode"] == best["mode"]) & (t["filter"] == best["filter"])
           & (t["exit"] == best["exit"])]
    write_report(bt, a.capital, f"{a.symbol} Darvas {best['box']} {best['mode']} {best['filter']} {best['exit']}", out)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 400)
    b1 = cand.drop_duplicates(["date", "box", "brk_no"])
    print(f"\n{len(seen)} days; breakouts per box setting:")
    print(b1.groupby(["box", "rel"]).size().unstack().assign(total=lambda x: x.sum(axis=1)).to_string())
    print(f"\nMedian box: {b1['box_bars'].median():.0f} candles, {b1['box_atr'].median():.2f} ATR high")
    print(f"\nRobustness by mode x filter x exit across the {summ['box'].nunique()} box settings (net of costs, R = 20% of fill)")
    print(rob.round(3).to_string(index=False))
    print("\nTop 15 variants by net Rs")
    cols = list(KEYS) + ["trades", "target_%", "stop_%", "win_%", "avg_ret_%", "PF", "max_consec_loss",
                         "best_%", "worst_%", "net_rs", "max_dd_rs", "avg_R_H1", "avg_R_H2"]
    print(summ.sort_values("net_rs", ascending=False).head(15)[cols].round(2).to_string(index=False))
    print("\nEvery breakout, avg R net by regime relation (1:2 TP40 exit; columns = size / mean)")
    print(by_reg.loc["1:2 (TP40)"].to_string())
    print("\nAll variants")
    print(summ[cols + ["avg_R", "CE", "PE", "best_rs", "worst_rs", "avg_rs"]].round(2).to_string(index=False))
    print(f"\nReport: {out}")


if __name__ == "__main__":
    main()
