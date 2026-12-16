"""Strategy 2 backtest: opening range breakout / rejection, ITM-1 weekly CE or PE (engine/orb.py).

    python -m strategy_lab.run_orb
    python -m strategy_lab.run_orb --start 2025-01-01 --end 2025-03-31
Writes reports/orb_{symbol}_{ts}/: trades.parquet, summary.csv, tp_reach.csv, by_regime.csv and the
CE vs PE report (equity_drawdown.png, metrics_table.png) for the best variant.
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
from strategy_lab.engine.orb import run_day
from strategy_lab.regimes.intraday import clean_spot, to_3min
from strategy_lab.run_options_edge import daily_context
from strategy_lab.run_options_strategy import day_tags

H2_START = "2024-01-01"


def _work(args):
    path, spot1, cfg, chg, start, end = args
    panel = pd.read_parquet(path)
    out = []
    for d, day in panel.groupby(panel["ts"].dt.normalize()):
        if d.date() in SPECIAL_SESSIONS or not (start <= d <= end):
            continue
        s1 = spot1[spot1.index.normalize() == d]
        if len(s1) < 300:
            continue
        try:
            out.append((d, run_day(s1, to_3min(s1), day, cfg, chg)))
        except Exception as e:
            print(f"  skip {d.date()}: {e!r}", flush=True)
    return out


def _day_t(t: pd.DataFrame) -> float:
    d = t.groupby("date")["R_net"].sum()
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) > 4 and d.std() > 0 else np.nan


def _row(t: pd.DataFrame) -> dict:
    r = t["R_net"]
    eq = t.sort_values("fill_time")["net"].cumsum()
    wins, losses = t.loc[t["net"] > 0, "net"].sum(), -t.loc[t["net"] <= 0, "net"].sum()
    h1, h2 = t[t["date"] < H2_START], t[t["date"] >= H2_START]
    return {"trades": len(t), "CE": int((t["opt"] == "CE").sum()), "PE": int((t["opt"] == "PE").sum()),
            "days": t["date"].nunique(), "win_%": 100 * (r > 0).mean(), "avg_R": r.mean(), "t_day": _day_t(t),
            "PF": wins / losses if losses else np.nan, "net_rs": t["net"].sum(),
            "max_dd_rs": float((eq.cummax().clip(lower=0) - eq).max()),
            "avg_R_H1": h1["R_net"].mean(), "avg_R_H2": h2["R_net"].mean(),
            "net_H1": h1["net"].sum(), "net_H2": h2["net"].sum(),
            "avg_R_CE": t.loc[t["opt"] == "CE", "R_net"].mean(), "avg_R_PE": t.loc[t["opt"] == "PE", "R_net"].mean()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NIFTY")
    ap.add_argument("--start", default="2020-12-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--capital", type=float, default=100_000, help="account size for the % report")
    a = ap.parse_args()

    settings = load_settings()
    cfg = yaml.safe_load(open(CONFIG_DIR / "orb.yaml", encoding="utf-8"))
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
        jobs.append((f, spot1[(spot1.index >= f0) & (spot1.index < f0 + pd.Timedelta(days=5))], cfg, chg, start, end))
    print(f"{a.symbol}: {len(files)} panel files, {len(days)} trading days", flush=True)

    parts, seen = [], set()
    with ProcessPoolExecutor() as ex:
        for res in ex.map(_work, jobs, chunksize=4):
            for d, t in res:
                if d not in seen:
                    seen.add(d)
                    parts.append(t)
    t = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    tags = day_tags(a.symbol)
    t["expiry_day"] = t["date"].map(tags["expiry_day"]).fillna(False).astype(bool)
    reg_path = raw.parent / "derived" / f"intraday_regime_{a.symbol}.parquet"
    if reg_path.exists():
        reg = pd.read_parquet(reg_path)[["vol_regime", "trend_regime", "iv_regime"]]
        t = t.join(reg, on="t_sig")
    t["daily_vol"] = t["date"].map(daily_context(a.symbol)["vol"])

    keys = ["window", "mode", "exit"]
    rows = []
    for exp in ("kept", "skipped"):
        tt = t if exp == "kept" else t[~t["expiry_day"]]
        for k, g in tt.groupby(keys):
            rows.append({**dict(zip(keys, k)), "expiry_day": exp, **_row(g)})
    summ = pd.DataFrame(rows)

    hold = t[t["exit"] == "HOLD"]
    reach = (hold.groupby(["window", "mode", "opt"])["reach"].value_counts(normalize=True)
             .mul(100).unstack().fillna(0).round(1))
    reach.columns = [f"max {int(c * 100)}%" if c else "< 30%" for c in reach.columns]
    reach["trades"] = hold.groupby(["window", "mode", "opt"]).size()

    out = root_path(settings["paths"]["reports_dir"]) / f"orb_{a.symbol}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out / "trades.parquet")
    summ.to_csv(out / "summary.csv", index=False)
    reach.to_csv(out / "tp_reach.csv")

    best = summ[summ["expiry_day"] == "kept"].sort_values("net_rs", ascending=False).iloc[0]
    bt = t[(t["window"] == best["window"]) & (t["mode"] == best["mode"]) & (t["exit"] == best["exit"])]
    reg_rows = []
    for col in ("vol_regime", "trend_regime", "iv_regime", "daily_vol", "expiry_day"):
        if col in bt:
            for k, g in bt.groupby(col):
                reg_rows.append({"regime": col, "value": k, **_row(g)})
    by_reg = pd.DataFrame(reg_rows)
    by_reg.to_csv(out / "by_regime.csv", index=False)
    write_report(bt, a.capital, f"{a.symbol} ORB {best['window']} {best['mode']} {best['exit']}", out)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cols = keys + ["trades", "CE", "PE", "win_%", "avg_R", "t_day", "PF", "net_rs", "max_dd_rs",
                   "avg_R_H1", "avg_R_H2", "avg_R_CE", "avg_R_PE"]
    print(f"\n{len(seen)} days, {len(t[(t['mode'] == 'BREAKOUT') & (t['exit'] == 'HOLD')])} breakout trades (HOLD)")
    print("\nAll variants, expiry days kept (R = 20% of fill, net of costs)")
    print(summ[summ["expiry_day"] == "kept"][cols].round(3).to_string(index=False))
    print("\nSame, expiry days skipped")
    print(summ[summ["expiry_day"] == "skipped"][cols].round(3).to_string(index=False))
    print("\nHighest target level reached before stop / 15:15 (HOLD path, % of trades, each trade once)")
    print(reach.to_string())
    print(f"\nBest variant {best['window']} {best['mode']} {best['exit']} by regime")
    print(by_reg[["regime", "value", "trades", "win_%", "avg_R", "t_day", "net_rs", "avg_R_H1", "avg_R_H2"]]
          .round(3).to_string(index=False))
    print(f"\nReport: {out}")


if __name__ == "__main__":
    main()
