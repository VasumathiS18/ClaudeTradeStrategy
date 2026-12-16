"""Backtest the intraday 3-min base-breakout strategy on NIFTY ITM-1 weekly calls.

    python -m strategy_lab.run_options_strategy                 # full run, all variants
    python -m strategy_lab.run_options_strategy --start 2025-01-01 --end 2025-03-31

Writes reports/opt01_{symbol}_{ts}/: summary.csv (every variant), trades.parquet, orders.parquet,
signals.csv, and prints the main tables.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from strategy_lab.config import CONFIG_DIR, load_settings, load_strategy_config, root_path
from strategy_lab.data.expiry import SPECIAL_SESSIONS, expiry_calendar
from strategy_lab.data.fetch import load_daily
from strategy_lab.engine.options_intraday import run_day
from strategy_lab.strategies import s01_mtf_pullback_breakout as s01

HALVES = [("H1 2020-12..2023", "2020-12-01", "2023-12-31"), ("H2 2024..2026", "2024-01-01", "2026-12-31")]


def _work(args):
    path, cfg, chg, start, end = args
    panel = pd.read_parquet(path)
    out = []
    for d, day in panel.groupby(panel["ts"].dt.normalize()):
        if d.date() in SPECIAL_SESSIONS or not (start <= d <= end):
            continue
        try:
            out.append((d, *run_day(day, cfg, chg)))
        except Exception as e:  # one bad day must not stop the run
            print(f"  skip {d.date()}: {e!r}", flush=True)
    return out


def day_tags(symbol: str) -> pd.DataFrame:
    daily = load_daily(symbol, refresh=False)
    p = load_strategy_config("s01")["params"]
    g = s01.gate(daily, p)["gate"]
    sig = s01.signals(daily, p)
    nxt = pd.Series(daily.index[1:], index=daily.index[:-1])
    g2_days = set(nxt.reindex(sig["date"]).dropna())
    cal = expiry_calendar(daily.loc["2020-11-01":].index, symbol)
    t = pd.DataFrame(index=daily.index)
    t["G1"] = g.shift(1).astype("boolean").fillna(False).astype(bool)         # gate known at the previous close
    t["G2"] = t.index.isin(g2_days)
    t["expiry_day"] = t.index.isin(cal[cal.index == cal].index)
    return t


def _max_dd(x: np.ndarray) -> float:
    eq = np.cumsum(x)
    return float(np.max(np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq)) if len(x) else 0.0


def _streak(x: np.ndarray) -> int:
    best = cur = 0
    for v in x:
        cur = cur + 1 if v <= 0 else 0
        best = max(best, cur)
    return best


def _day_t(tr: pd.DataFrame) -> float:
    d = tr.groupby("date")["R_net"].sum()
    if len(d) < 5 or d.std() == 0:
        return np.nan
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))


def stats(tr: pd.DataFrame, od: pd.DataFrame, mkt: pd.DataFrame | None) -> dict:
    placed = od["status"].isin(["filled", "missed", "too_expensive"]).sum()
    r = tr["R_net"].to_numpy()
    wins, losses = tr.loc[tr["net"] > 0, "net"].sum(), -tr.loc[tr["net"] <= 0, "net"].sum()
    out = {"orders": int(placed), "trades": len(tr), "fill_%": 100 * len(tr) / placed if placed else np.nan,
           "trade_days": tr["date"].nunique(), "win_%": 100 * (r > 0).mean() if len(r) else np.nan,
           "avg_win_R": r[r > 0].mean() if (r > 0).any() else np.nan,
           "avg_loss_R": r[r <= 0].mean() if (r <= 0).any() else np.nan,
           "avg_R": r.mean() if len(r) else np.nan, "t_day": _day_t(tr) if len(r) else np.nan,
           "PF": wins / losses if losses > 0 else np.nan, "net_rs": tr["net"].sum(),
           "max_dd_rs": _max_dd(tr.sort_values("fill_time")["net"].to_numpy()),
           "worst_streak": _streak(tr.sort_values("fill_time")["R_net"].to_numpy())}
    for name, a, b in HALVES:
        h = tr[(tr["date"] >= a) & (tr["date"] <= b)]
        out[f"avg_R {name[:2]}"] = h["R_net"].mean() if len(h) else np.nan
        out[f"net_rs {name[:2]}"] = h["net"].sum()
    if mkt is not None:
        missed = od.loc[od["status"] == "missed", "sig_id"]
        mw = mkt[mkt["sig_id"].isin(missed)]
        out["missed_winners"] = int((mw["net"] > 0).sum())
        out["missed_winners_rs"] = mw.loc[mw["net"] > 0, "net"].sum()
    return out


def summarize(trades: pd.DataFrame, orders: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
    rows = []
    trades = trades.join(tags, on="date")
    orders = orders.join(tags, on="date")
    day_sets = {"G0_all": None, "G1_gate": "G1", "G2_daily_signal": "G2"}
    for gname, col in day_sets.items():
        for skip_exp in (False, True):
            tm = pd.Series(True, index=trades.index) if col is None else trades[col]
            om = pd.Series(True, index=orders.index) if col is None else orders[col]
            if skip_exp:
                tm, om = tm & ~trades["expiry_day"], om & ~orders["expiry_day"]
            T, O = trades[tm], orders[om]
            for (sf, ev, ex), tr in T.groupby(["filter", "entry", "exit"]):
                od = O[(O["filter"] == sf) & (O["entry"] == ev) & (O["exit"] == ex)]
                mkt = None if ev == "MKT" else T[(T["filter"] == sf) & (T["entry"] == "MKT") & (T["exit"] == ex)]
                rows.append({"days": gname, "expiry_day": "skipped" if skip_exp else "kept",
                             "filter": sf, "entry": ev, "exit": ex, **stats(tr, od, mkt)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NIFTY")
    ap.add_argument("--start", default="2020-12-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()

    settings = load_settings()
    cfg = yaml.safe_load(open(CONFIG_DIR / "opt01.yaml", encoding="utf-8"))
    chg = settings["options"]["charges"]
    raw = root_path(settings["paths"]["raw_dir"])
    files = sorted((raw / "options" / a.symbol / "WEEK1").glob("*.parquet"))
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)
    files = [f for f in files if start - pd.Timedelta(days=4) <= pd.Timestamp(f.stem) <= end]
    print(f"{a.symbol}: {len(files)} panel files, {a.start} -> {a.end}", flush=True)

    sigs, trs, ods, seen = [], [], [], set()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(_work, [(f, cfg, chg, start, end) for f in files], chunksize=4):
            for d, sg, tr, od in res:
                if d in seen:            # a day can sit in two files from older downloads
                    continue
                seen.add(d)
                sigs.append(sg), trs.append(tr), ods.append(od)
    sig = pd.concat([s for s in sigs if not s.empty], ignore_index=True)
    trades = pd.concat([t for t in trs if not t.empty], ignore_index=True)
    orders = pd.concat([o for o in ods if not o.empty], ignore_index=True)
    tags = day_tags(a.symbol)
    print(f"{len(seen)} days, {len(sig)} signals on {sig['date'].nunique()} days "
          f"({len(sig) / len(seen):.2f} per day); G1 days {int(tags.loc[list(seen), 'G1'].sum())}, "
          f"G2 days {int(tags.loc[list(seen), 'G2'].sum())}", flush=True)

    summ = summarize(trades, orders, tags)
    out = root_path(settings["paths"]["reports_dir"]) / f"opt01_{a.symbol}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "summary.csv", index=False)
    trades.to_parquet(out / "trades.parquet")
    orders.to_parquet(out / "orders.parquet")
    sig.to_csv(out / "signals.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["entry", "exit", "orders", "trades", "fill_%", "win_%", "avg_win_R", "avg_loss_R", "avg_R", "t_day",
            "PF", "net_rs", "max_dd_rs", "worst_streak", "avg_R H1", "avg_R H2", "missed_winners"]
    base = summ[(summ["days"] == "G0_all") & (summ["expiry_day"] == "kept") & (summ["filter"] == "none")]
    print("\nAll days, no filter (R = 20% of fill; net of costs)")
    print(base[cols].round(3).to_string(index=False))
    print("\nBest 15 variants by net Rs with >= 100 trades (any day set / filter)")
    big = summ[summ["trades"] >= 100].sort_values("net_rs", ascending=False).head(15)
    print(big[["days", "expiry_day", "filter"] + cols].round(3).to_string(index=False))
    print(f"\nReport: {out}")


if __name__ == "__main__":
    main()
