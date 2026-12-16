"""Milestone 2: regime classification + timeline.

    python -m strategy_lab.run_regimes --symbol NIFTY [--vol-source vix] [--min-seg 10]
"""
import argparse
from datetime import datetime

import pandas as pd

from strategy_lab.config import load_settings, root_path
from strategy_lab.data.fetch import load_daily
from strategy_lab.regimes.classifier import classify, smoothed_timeline, time_share, timeline

pd.set_option("display.width", 180)
pd.set_option("display.max_rows", 200)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NIFTY")
    ap.add_argument("--vol-source", choices=["atr_pct", "vix"])
    ap.add_argument("--min-seg", type=int, default=10, help="smoothing for the readable timeline only")
    args = ap.parse_args()

    settings = load_settings()
    cfg = dict(settings["regime"])
    if args.vol_source:
        cfg["vol_source"] = args.vol_source

    daily = load_daily(args.symbol, refresh=False)
    vix = load_daily("INDIAVIX", settings["aux_symbols"]["INDIAVIX"], refresh=False) if cfg["vol_source"] == "vix" else None
    reg = classify(daily, cfg, vix)
    valid = reg[reg["regime_key"] != "NA"]

    out_dir = root_path(settings["paths"]["reports_dir"]) / f"regimes_{args.symbol}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = timeline(valid)
    smooth = smoothed_timeline(valid, "regime_key", args.min_seg)
    trend_smooth = smoothed_timeline(valid, "trend", args.min_seg)
    shares = {c: time_share(valid, c) for c in ["regime_key", "trend", "vol", "context"]}

    yearly = pd.crosstab(valid.index.year, valid["trend"], normalize="index").mul(100).round(0)
    yearly["dominant_vol"] = valid.groupby(valid.index.year)["vol"].agg(lambda s: s.value_counts().idxmax())
    yearly["year_chg_pct"] = (valid.groupby(valid.index.year)["close"].agg(lambda s: s.iloc[-1] / s.iloc[0] - 1) * 100).round(1)
    yearly.index.name = "year"

    reg[["close", "sma_long", "sma_mid", "sma_mid_slope", "adx", "vol_metric", "vol_pct", "dd_from_ath",
         "trend", "vol", "context", "regime_key"]].round(4).to_csv(out_dir / "regime_daily.csv")
    raw.to_csv(out_dir / "regime_timeline.csv", index=False)
    smooth.to_csv(out_dir / "regime_timeline_smoothed.csv", index=False)
    trend_smooth.to_csv(out_dir / "trend_timeline_smoothed.csv", index=False)
    pd.concat({k: v.reset_index().rename(columns={k: "label"}) for k, v in shares.items()}, names=["dimension"]) \
        .droplevel(1).to_csv(out_dir / "regime_summary.csv")
    yearly.to_csv(out_dir / "regime_by_year.csv")

    print(f"\n{args.symbol}: {valid.index.min().date()} -> {valid.index.max().date()}  "
          f"({len(valid)} classified bars, first {len(reg) - len(valid)} bars are indicator warm-up)  "
          f"vol source: {cfg['vol_source']}")
    for k, v in shares.items():
        print(f"\n% time by {k}")
        print(v.to_string())
    print(f"\nRaw regime_key segments: {len(raw)} (median {raw['bars'].median():.0f} bars) — "
          f"labels flip often day-to-day; trades use the raw label at entry.")
    print(f"\nTrend timeline, segments < {args.min_seg} bars merged into the previous one ({len(trend_smooth)} segments)")
    print(trend_smooth.to_string(index=False))
    print("\nBy year (% of days in each trend)")
    print(yearly.to_string())
    last = reg.iloc[-1]
    print(f"\nLatest ({reg.index[-1].date()}): {last['regime_key']}  context={last['context']}  "
          f"ADX={last['adx']:.1f}  vol_pct={last['vol_pct']:.0f}  dd_from_ATH={last['dd_from_ath']:.1%}")
    print(f"\nCSV files written to {out_dir}")


if __name__ == "__main__":
    main()
