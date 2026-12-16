"""Strategy 3 backtest: intraday Darvas box breakout (engine/darvas.py), ITM-1 weekly CE or PE.

    python -m strategy_lab.run_darvas                                   # last year
    python -m strategy_lab.run_darvas --start 2020-12-01 --end 2026-12-14
Writes reports/darvas_{symbol}_{ts}/: trades.parquet, summary.csv, tp_reach.csv and the CE vs PE
report (equity_drawdown.png, metrics_table.png) for the best variant.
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
from strategy_lab.data.fetch import load_daily, load_intraday
from strategy_lab.engine.darvas import candidates
from strategy_lab.engine.orb import select, size_and_cost
from strategy_lab.regimes.intraday import clean_spot, to_3min
from strategy_lab.run_options_strategy import day_tags

KEYS = ("tight", "volume", "exit")


def _work(args):
    path, spot1, cfg, start, end = args
    panel = pd.read_parquet(path)
    out = []
    for d, day in panel.groupby(panel["ts"].dt.normalize()):
        if d.date() in SPECIAL_SESSIONS or not (start <= d <= end):
            continue
        s1 = spot1[spot1.index.normalize() == d]
        if len(s1) < 300:
            continue
        try:
            out.append((d, candidates(to_3min(s1), day, cfg)))
        except Exception as e:
            print(f"  skip {d.date()}: {e!r}", flush=True)
    return out


def _streak(x: np.ndarray) -> int:
    best = cur = 0
    for v in x:
        cur = cur + 1 if v <= 0 else 0
        best = max(best, cur)
    return best


def row(t: pd.DataFrame) -> dict:
    t = t.sort_values("fill_time")
    ret = t["net"] / (t["fill_px"] * t["qty"]) * 100          # % of premium paid, after costs
    wins, losses = t.loc[t["net"] > 0, "net"].sum(), -t.loc[t["net"] <= 0, "net"].sum()
    eq = t["net"].cumsum()
    n = len(t)
    return {"trades": n, "CE": int((t["opt"] == "CE").sum()), "PE": int((t["opt"] == "PE").sum()),
            "target_%": 100 * (t["reason"] == "target").mean(), "stop_%": 100 * (t["reason"] == "stop").mean(),
            "time_%": 100 * t["reason"].isin(["time", "data_end"]).mean(),
            "win_%": 100 * (t["net"] > 0).mean(), "avg_ret_%": ret.mean(), "avg_rs": t["net"].mean(),
            "avg_R": t["R_net"].mean(), "PF": wins / losses if losses else np.nan,
            "max_consec_loss": _streak(t["net"].to_numpy()),
            "best_%": ret.max(), "worst_%": ret.min(), "best_rs": t["net"].max(), "worst_rs": t["net"].min(),
            "net_rs": t["net"].sum(), "max_dd_rs": float((eq.cummax().clip(lower=0) - eq).max()),
            "avg_R_CE": t.loc[t["opt"] == "CE", "R_net"].mean(), "avg_R_PE": t.loc[t["opt"] == "PE", "R_net"].mean()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NIFTY")
    ap.add_argument("--start", default="2025-12-15")
    ap.add_argument("--end", default="2026-12-14")
    ap.add_argument("--capital", type=float, default=100_000, help="account size for the % report")
    a = ap.parse_args()

    settings = load_settings()
    cfg = yaml.safe_load(open(CONFIG_DIR / "darvas.yaml", encoding="utf-8"))
    p, var = cfg["params"], cfg["variants"]
    chg = settings["options"]["charges"]
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)
    daily = load_daily(a.symbol, refresh=False)
    days = [d for d in daily.index if start <= d <= end and d.date() not in SPECIAL_SESSIONS]
    spot1 = clean_spot(load_intraday(a.symbol, refresh=False), days)
    raw = root_path(settings["paths"]["raw_dir"])
    files = [f for f in sorted((raw / "options" / a.symbol / "WEEK1").glob("*.parquet"))
             if start - pd.Timedelta(days=4) <= pd.Timestamp(f.stem) <= end]
    jobs = []
    for f in files:
        f0 = pd.Timestamp(f.stem)
        jobs.append((f, spot1[(spot1.index >= f0) & (spot1.index < f0 + pd.Timedelta(days=5))], cfg, start, end))
    print(f"{a.symbol}: {len(files)} panel files, {len(days)} trading days {a.start} -> {a.end}", flush=True)

    parts, seen = [], set()
    with ProcessPoolExecutor() as ex:
        for res in ex.map(_work, jobs, chunksize=4):
            for d, c in res:
                if d not in seen:
                    seen.add(d)
                    parts.append(c)
    cand = pd.concat([c for c in parts if not c.empty], ignore_index=True)

    sel = []
    for vname, k in var["volume"].items():
        c = cand.assign(volume=vname)
        take = np.ones(len(c), bool) if k is None else (c["vol_ratio"] >= k).to_numpy()
        sel.append(select(c, take, p["max_trades_per_day"], KEYS))
    t = size_and_cost(pd.concat(sel, ignore_index=True), p["capital"], p["lot_size"], chg, p["stop_pct"])
    t["expiry_day"] = t["date"].map(day_tags(a.symbol)["expiry_day"]).fillna(False).astype(bool)

    summ = pd.DataFrame([{**dict(zip(KEYS, k)), **row(g)} for k, g in t.groupby(list(KEYS), sort=False)])
    hold = t[t["exit"].str.startswith("HOLD")]
    reach = (hold.groupby(["tight", "volume"])["reach"].value_counts(normalize=True)
             .mul(100).unstack().fillna(0).round(1))
    reach.columns = [f"max +{int(c * 100)}%" if c else "< +30%" for c in reach.columns]
    reach["trades"] = hold.groupby(["tight", "volume"]).size()

    out = root_path(settings["paths"]["reports_dir"]) / f"darvas_{a.symbol}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out / "trades.parquet")
    summ.to_csv(out / "summary.csv", index=False)
    reach.to_csv(out / "tp_reach.csv")
    best = summ[~summ["exit"].str.startswith("HOLD")].sort_values("net_rs", ascending=False).iloc[0]
    bt = t[(t["tight"] == best["tight"]) & (t["volume"] == best["volume"]) & (t["exit"] == best["exit"])]
    write_report(bt, a.capital, f"{a.symbol} Darvas {best['tight']} {best['volume']} {best['exit']}", out)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    cols = list(KEYS) + ["trades", "CE", "PE", "target_%", "stop_%", "time_%", "win_%", "avg_ret_%", "avg_rs",
                         "PF", "max_consec_loss", "best_%", "worst_%", "net_rs", "max_dd_rs", "avg_R_CE", "avg_R_PE"]
    print(f"\n{len(seen)} days, {cand[cand['exit'] == cand['exit'].iloc[0]].groupby('tight').size().to_dict()} "
          f"breakout signals per tightness (before one-at-a-time / 3-a-day)")
    print("\nAll variants (net of costs; returns as % of premium paid)")
    print(summ[cols].round(2).to_string(index=False))
    print("\nHighest target reached before stop / 15:15 (HOLD path, % of trades)")
    print(reach.to_string())
    print(f"\nReport: {out}")


if __name__ == "__main__":
    main()
