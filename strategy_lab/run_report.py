"""Equity/drawdown chart + metrics table for one variant of a backtest run.

    python -m strategy_lab.run_report --run reports/opt01_NIFTY_20261215_205639 --entry MKT --exit A_hold
    python -m strategy_lab.run_report --run ... --filter pcr+trend --entry L15 --exit C_3R --skip-expiry
Writes into {run}/report_{variant}/: equity_drawdown.png, metrics_table.png, metrics.csv.
"""
import argparse
from pathlib import Path

import pandas as pd

from strategy_lab.analytics.report import write_report
from strategy_lab.run_options_strategy import day_tags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="report folder containing trades.parquet")
    ap.add_argument("--filter", default="none")
    ap.add_argument("--entry", default="MKT")
    ap.add_argument("--exit", default="A_hold")
    ap.add_argument("--skip-expiry", action="store_true")
    ap.add_argument("--capital", type=float, default=100_000)
    ap.add_argument("--symbol", default="NIFTY")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    run = Path(a.run)
    t = pd.read_parquet(run / "trades.parquet")
    for col, val in (("filter", a.filter), ("entry", a.entry), ("exit", a.exit)):
        if col in t:
            t = t[t[col] == val]
    if "opt" not in t:
        t = t.assign(opt="CE")                       # opt01 buys calls only
    if a.skip_expiry:
        t = t[~t["date"].map(day_tags(a.symbol)["expiry_day"]).fillna(False).astype(bool)]
    if t.empty:
        raise SystemExit("no trades for that variant")
    tag = f"{a.filter}_{a.entry}_{a.exit}" + ("_noexpiry" if a.skip_expiry else "")
    out = run / f"report_{tag}"
    out.mkdir(exist_ok=True)
    name = a.name or f"{a.symbol} {run.name.split('_')[0]} ({a.entry}, {a.exit}{', filter ' + a.filter if a.filter != 'none' else ''})"
    m = write_report(t, a.capital, name, out)
    for k, v in m.items():
        print(f"  {k:32s} {v}")
    print(f"\nReport: {out}")


if __name__ == "__main__":
    main()
