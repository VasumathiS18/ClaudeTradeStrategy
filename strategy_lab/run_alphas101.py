"""Backtest the 101 formulaic alphas on NIFTY and SENSEX, one formula at a time.

    python -m strategy_lab.run_alphas101 [--raw DIR] [--out DIR]

Writes scan.csv: one row per symbol x timeframe x formula x rule, with the paper's sign.
Column prefixes: (none) = whole period, is_ = first period, oos_ = second period.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_lab.alphas101.backtest import (
    bar_returns, bh_qvalues, chance_win_rate, percentile, positions, shift_pvalue, signal, summarise, trades,
)
from strategy_lab.alphas101.data import load_all
from strategy_lab.alphas101.formulas import ALPHAS, INDUSTRY, Alphas
from strategy_lab.config import load_settings, load_strategy_config, root_path

_DATA: dict = {}


def period_bounds(cfg: dict, symbol: str, bpd: int, volume: bool = False) -> tuple[pd.Timestamp, pd.Timestamp]:
    p = cfg["periods"]["daily" if bpd == 1 else "intraday_volume" if volume else "intraday"]
    return tuple(pd.Timestamp(v[symbol] if isinstance(v, dict) else v) for v in (p["start"], p["split"]))


def alpha_signals(bars: pd.DataFrame, window: int, n: int, rules) -> tuple[dict[str, np.ndarray] | None, bool]:
    """({rule: +1/0/-1 per bar}, uses volume); None when the formula needs volume the bars do not have."""
    a = Alphas(bars, window)
    try:
        pct = percentile(a.compute(n), window)
    except KeyError:
        return None, True
    return {r: signal(pct, r) for r in rules}, a.used_volume


def _one(job) -> list[dict]:
    cfg, symbol, tf, n = job
    bars, bpd = _DATA[symbol, tf]
    sigs, volume = alpha_signals(bars, cfg["timeframes"][tf]["rank_window"], n, cfg["rules"])
    base = {"symbol": symbol, "tf": tf, "alpha": n, "uses_volume": volume, "industry_proxy": n in INDUSTRY}
    if sigs is None:
        return [{**base, "rule": r, "status": "needs volume"} for r in cfg["rules"]]
    start, split = period_bounds(cfg, symbol, bpd, volume)
    keep = bars.index >= start
    idx = bars.index[keep]
    o, c, cost = bars["open"].to_numpy(), bars["close"].to_numpy(), cfg["cost_round_trip"]
    ret, ret_close = (bar_returns(o, c, bpd, f)[keep] for f in ("open", "close"))
    years = (idx[-1] - idx[0]).days / 365.25
    oos_years = (idx[-1] - split).days / 365.25
    cut = int((idx < split).sum())
    rows = []
    for rule, sig in sigs.items():
        pos = positions(sig, bpd)[keep]
        t = trades(pos, ret, bpd, cost)
        row = {**base, "rule": rule, "status": "ok", **summarise(t, years)}
        if len(t) >= cfg["min_trades"]:
            first = t["start"] < cut
            row |= {f"is_{k}": v for k, v in summarise(t[first], years - oos_years).items()}
            row |= {f"oos_{k}": v for k, v in summarise(t[~first], oos_years).items()}
            row["p_chance"] = shift_pvalue(pos, ret, bpd)
            row["p_chance_oos"] = shift_pvalue(pos[cut:], ret[cut:], bpd)
            if bpd == 1:
                row["closefill_net_pct_yr"] = summarise(trades(pos, ret_close, 1, cost), years)["net_pct_yr"]
            if row["win"] > 0.5:
                row["chance_win"], row["chance_win_95"] = chance_win_rate(pos, ret, bpd, cost)
        else:
            row["status"] = "too few trades"
        rows.append(row)
    return rows


def scan(raw: Path, cfg: dict) -> pd.DataFrame:
    for s in cfg["symbols"]:
        for tf, v in load_all(raw, s, cfg["timeframes"]).items():
            _DATA[s, tf] = v
    jobs = [(cfg, s, tf, n) for s in cfg["symbols"] for tf in cfg["timeframes"] for n in ALPHAS]
    with ProcessPoolExecutor() as ex:
        out = pd.DataFrame([r for rows in ex.map(_one, jobs, chunksize=8) for r in rows])
    ok = out["p_chance"].notna()
    p = out.loc[ok, "p_chance"]
    out.loc[ok, "q_chance"] = bh_qvalues(p)
    out.loc[ok, "q_inverse"] = bh_qvalues(1 - p + 1e-9)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=root_path(load_settings()["paths"]["raw_dir"]))
    ap.add_argument("--out", type=Path, default=root_path(load_settings()["paths"]["reports_dir"]) / "alphas101")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df = scan(a.raw, load_strategy_config("alphas101"))
    df.to_csv(a.out / "scan.csv", index=False)
    print(df.groupby(["symbol", "tf", "status"]).size().to_string())
    win = df[df["win"] > 0.5]
    print(f"win rate > 50% after costs: {len(win)} rows, {win['alpha'].nunique()} formulas -> {a.out / 'scan.csv'}")


if __name__ == "__main__":
    main()
