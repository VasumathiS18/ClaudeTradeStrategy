"""Milestone 1: verify security IDs, fetch + cache max daily history, show D/W/M samples.

    python -m strategy_lab.run_fetch            # incremental (full probe on first run)
    python -m strategy_lab.run_fetch --no-refresh
"""
import argparse

import pandas as pd

from strategy_lab.config import load_settings
from strategy_lab.data.dhan_client import DataPlanInactive, DhanDataError, get_client
from strategy_lab.data.fetch import find_indices, load_daily, security_master
from strategy_lab.data.resample import resample

pd.set_option("display.width", 160)
pd.set_option("display.float_format", "{:,.2f}".format)


def verify_ids(settings: dict) -> None:
    master = security_master()
    specs = {**settings["symbols"], **settings.get("aux_symbols", {})}
    found = find_indices(master, [s["master_symbol"] for s in specs.values()])
    print("\nSecurity master check")
    rows = []
    for name, s in specs.items():
        hit = found[found["SEM_TRADING_SYMBOL"].str.upper() == s["master_symbol"].upper()]
        master_id = str(hit["SEM_SMST_SECURITY_ID"].iloc[0]) if len(hit) else "-"
        rows.append({"symbol": name, "config_id": s["security_id"], "master_id": master_id,
                     "exchange": hit["SEM_EXM_EXCH_ID"].iloc[0] if len(hit) else "-",
                     "ok": "yes" if master_id == s["security_id"] else "MISMATCH"})
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-refresh", action="store_true")
    args = ap.parse_args()

    settings = load_settings()
    verify_ids(settings)

    dhan = None if args.no_refresh else get_client()
    specs = {**settings["symbols"], **settings.get("aux_symbols", {})}
    summary, frames = [], {}
    for sym, spec in specs.items():
        try:
            df = load_daily(sym, spec, refresh=not args.no_refresh, dhan=dhan)
        except DataPlanInactive as e:
            raise SystemExit(str(e))
        except DhanDataError as e:
            print(f"{sym}: {e}")
            continue
        frames[sym] = df
        w, m = resample(df, "W"), resample(df, "M")
        summary.append({"symbol": sym, "earliest": df.index.min().date(), "latest": df.index.max().date(),
                        "daily_bars": len(df), "weekly_bars": len(w), "monthly_bars": len(m),
                        "last_close": df["close"].iloc[-1]})

    print("\nHistory available (max fetched)")
    print(pd.DataFrame(summary).to_string(index=False))

    for sym in settings["symbols"]:
        if sym not in frames:
            continue
        df = frames[sym]
        cols = ["open", "high", "low", "close"]
        print(f"\n{sym} — daily (first 3 / last 3)")
        print(pd.concat([df[cols].head(3), df[cols].tail(3)]).to_string())
        w = resample(df, "W")
        print(f"\n{sym} — weekly W-FRI (last 4)")
        print(w[cols + ["first_date", "last_date", "complete"]].tail(4).to_string())
        m = resample(df, "M")
        print(f"\n{sym} — monthly (last 4)")
        print(m[cols + ["first_date", "last_date", "complete"]].tail(4).to_string())


if __name__ == "__main__":
    main()
