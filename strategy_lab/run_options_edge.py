"""Intraday options edge study on the downloaded panel.

    python -m strategy_lab.run_options_edge --symbol NIFTY [--every 15] [--rebuild]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import pandas as pd

from strategy_lab.analytics.edge_study import build_features
from strategy_lab.analytics.options_edge import add_buckets, bucket_table, consistency, day_samples
from strategy_lab.config import load_settings, root_path
from strategy_lab.data.expiry import SPECIAL_SESSIONS, expiry_calendar
from strategy_lab.data.fetch import load_daily
from strategy_lab.regimes.classifier import classify

pd.set_option("display.width", 230)
pd.set_option("display.max_rows", 400)

HALVES = {"H1 2020-12..2023": ("2020-12-01", "2023-12-31"), "H2 2024..2026": ("2024-01-01", "2026-12-31")}


def _process_file(args):
    path, expiry, every = args
    panel = pd.read_parquet(path)
    if panel.empty:
        return pd.DataFrame()
    out = []
    for d, day in panel.groupby(panel["ts"].dt.normalize()):
        if d.date() in SPECIAL_SESSIONS:
            continue
        try:
            out.append(day_samples(day, expiry, every))
        except Exception as e:  # one bad day should not stop the study
            print(f"  skip {path.stem}: {e}", flush=True)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def daily_context(symbol: str) -> pd.DataFrame:
    """Regime + Strategy #1 gate known at the previous close, indexed by trading day."""
    settings = load_settings()
    daily = load_daily(symbol, refresh=False)
    reg = classify(daily, settings["regime"])
    f = build_features(daily, reg)
    ctx = pd.DataFrame({
        "trend": reg["trend"], "vol": reg["vol"], "context": reg["context"],
        "s01_gate": ((reg["dd_from_ath"] <= 0.15) & (f["w_rsi_min3"].reindex(reg.index) <= 40))
        .map({True: "S01 gate ON", False: "S01 gate off"}),
    })
    return ctx.shift(1)  # known before day d opens


def build_samples(symbol: str, every: int, rebuild: bool) -> pd.DataFrame:
    settings = load_settings()
    raw = root_path(settings["paths"]["raw_dir"])
    cache = raw.parent / "derived" / f"options_samples_{symbol}_{every}m.parquet"
    cache.parent.mkdir(parents=True, exist_ok=True)
    files = sorted((raw / "options" / symbol / "WEEK1").glob("*.parquet"))
    done = pd.read_parquet(cache) if cache.exists() and not rebuild else pd.DataFrame()
    seen = set(done["ts"].dt.normalize().dt.strftime("%Y-%m-%d")) if not done.empty else set()
    todo = [p for p in files if p.stem not in seen]
    if todo:
        daily = load_daily(symbol, refresh=False)
        expiry = expiry_calendar(daily.loc["2020-11-01":].index, symbol)
        print(f"Building samples for {len(todo)} files ({len(files)} on disk)...", flush=True)
        with ProcessPoolExecutor() as ex:
            parts = list(ex.map(_process_file, [(p, expiry, every) for p in todo], chunksize=8))
        new = pd.concat([p for p in parts if not p.empty], ignore_index=True)
        done = pd.concat([done, new], ignore_index=True).sort_values(["ts", "opt"])
        # older downloads paired days differently, so a day can sit in two files
        done = done.drop_duplicates(["ts", "opt"], keep="last").reset_index(drop=True)
        done.to_parquet(cache)
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NIFTY")
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    s = build_samples(a.symbol, a.every, a.rebuild)
    ctx = daily_context(a.symbol)
    s = s.join(ctx, on=s["ts"].dt.normalize())
    s = add_buckets(s)
    tbl = bucket_table(s, HALVES)
    cons = consistency(tbl, *HALVES.keys())

    out = root_path(load_settings()["paths"]["reports_dir"]) / f"options_edge_{a.symbol}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    tbl.to_csv(out / "options_edge_by_half.csv", index=False)
    cons.to_csv(out / "options_edge_consistency.csv", index=False)

    days = s["ts"].dt.normalize()
    print(f"\n{a.symbol}: {days.nunique()} days {days.min().date()} -> {days.max().date()}, "
          f"{len(s)} simulated entries (every {a.every} min, ITM-1, -20% stop)")
    base = tbl[tbl["feature"] == "ALL"][["opt", "half", "n", "days", "win_1to1_%", "avgR_1to1", "avgR_hold"]]
    print("\nBaseline (any time, no filter)")
    print(base.to_string(index=False))
    show = cons[cons["verdict"].isin(["CONSISTENT", "weak, same sign", "FLIPPED"])]
    print("\nBuckets with an edge in at least one half (edge = avg R vs baseline, 1:1 exit; t clustered by day)")
    print(show.sort_values(["verdict", "opt", "feature"]).to_string(index=False) if len(show) else "none")
    print(f"\nCSV: {out}")


if __name__ == "__main__":
    main()
