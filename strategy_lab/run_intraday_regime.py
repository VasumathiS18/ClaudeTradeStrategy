"""Build the intraday 3-min regime table for NIFTY (see regimes/intraday.py).

    python -m strategy_lab.run_intraday_regime            # uses cached spot; --refresh to fetch new days
Writes strategy_lab/data/derived/intraday_regime_{symbol}.parquet and prints a summary.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from strategy_lab.config import load_settings, root_path
from strategy_lab.data.expiry import SPECIAL_SESSIONS, expiry_calendar
from strategy_lab.data.fetch import load_daily, load_intraday
from strategy_lab.regimes.intraday import classify, clean_spot, day_atm_iv, to_3min


def _iv_file(args):
    path, expiry = args
    panel = pd.read_parquet(path)
    out = []
    for d, day in panel.groupby(panel["ts"].dt.normalize()):
        if d.date() in SPECIAL_SESSIONS:
            continue
        try:
            out.append(day_atm_iv(day, expiry))
        except Exception as e:
            print(f"  iv skip {d.date()}: {e!r}", flush=True)
    return pd.concat(out) if out else pd.DataFrame()


def build(symbol: str = "NIFTY", refresh: bool = False) -> pd.DataFrame:
    settings = load_settings()
    daily = load_daily(symbol, refresh=False)
    days = [d for d in daily.index if d >= pd.Timestamp("2020-10-01") and d.date() not in SPECIAL_SESSIONS]
    spot = to_3min(clean_spot(load_intraday(symbol, refresh=refresh), days))

    raw = root_path(settings["paths"]["raw_dir"])
    files = sorted((raw / "options" / symbol / "WEEK1").glob("*.parquet"))
    expiry = expiry_calendar(daily.loc["2020-11-01":].index, symbol)
    with ProcessPoolExecutor() as ex:
        parts = list(ex.map(_iv_file, [(f, expiry) for f in files], chunksize=8))
    iv = pd.concat([p for p in parts if not p.empty])
    iv = iv[~iv.index.duplicated(keep="first")].sort_index()

    reg = classify(spot, iv)
    out = raw.parent / "derived" / f"intraday_regime_{symbol}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    reg.to_parquet(out)
    print(f"saved {out} ({len(reg)} bars, {reg['session'].nunique()} sessions)")
    return reg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NIFTY")
    ap.add_argument("--refresh", action="store_true", help="fetch new spot minutes from Dhan first")
    a = ap.parse_args()
    reg = build(a.symbol, a.refresh)
    act = reg[(reg["regime_state"] != "OPENING_BUFFER") & (reg.index >= "2020-12-01")]
    pd.set_option("display.width", 200)
    for col in ("vol_regime", "trend_regime", "iv_regime"):
        print(f"\n{col} share of bars (2020-12 on)")
        print((act[col].value_counts(normalize=True) * 100).round(1).to_string())
        seg = (act[col] != act[col].shift()) | (act["session"] != act["session"].shift())
        lens = seg.cumsum().value_counts()
        print(f"  segments {len(lens)}, median length {lens.median():.0f} bars, "
              f"raw->confirmed changes cut {1 - seg.sum() / ((act[col.replace('regime', 'raw')] != act[col.replace('regime', 'raw')].shift()) | (act['session'] != act['session'].shift())).sum():.0%}")


if __name__ == "__main__":
    main()
