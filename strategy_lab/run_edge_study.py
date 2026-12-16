"""Edge-stability study: do daily/weekly/monthly spot conditions shift the next day's
intraday move, and is that the same before and after COVID?

    python -m strategy_lab.run_edge_study --symbol NIFTY [--stop-bps 25]
"""
import argparse
from datetime import datetime

import pandas as pd

from strategy_lab.analytics.edge_study import build_features, run, verdict
from strategy_lab.config import load_settings, root_path
from strategy_lab.data.fetch import load_daily
from strategy_lab.regimes.classifier import classify

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

PERIODS = {"PRE 2007-2019": ("2007-01-01", "2019-12-31"), "POST 2020-12..2026": ("2020-12-01", "2026-12-31")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NIFTY")
    ap.add_argument("--stop-bps", type=float, default=25.0,
                    help="spot move against entry that ~equals a 20%% premium stop on an ITM-1 weekly call")
    args = ap.parse_args()

    settings = load_settings()
    daily = load_daily(args.symbol, refresh=False)
    reg = classify(daily, settings["regime"])
    f = build_features(daily, reg)
    f = f[reg.loc[f.index, "regime_key"] != "NA"]

    tbl = run(f, PERIODS, args.stop_bps)
    v = verdict(tbl, *PERIODS.keys())

    out = root_path(settings["paths"]["reports_dir"]) / f"edge_study_{args.symbol}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    tbl.to_csv(out / "edge_by_period.csv", index=False)
    v.to_csv(out / "edge_verdict.csv")

    for p in PERIODS:
        print(f"\n{args.symbol} — {p}  (next-day intraday move after the condition; stop proxy {args.stop_bps:.0f} bps)")
        print(tbl[tbl["period"] == p].drop(columns="period").to_string(index=False))
    print(f"\n{args.symbol} — verdict (edge = mean open->close vs that period's baseline, in bps)")
    print(v.to_string())
    print(f"\nCSV: {out}")


if __name__ == "__main__":
    main()
