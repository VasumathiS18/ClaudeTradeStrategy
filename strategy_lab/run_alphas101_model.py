"""Combine formulas and timeframes into walk-forward voting models.

    python -m strategy_lab.run_alphas101_model [--raw DIR] [--out DIR]

Writes models.csv (every variant tried, so none is hidden) and fills.csv (daily setups filled at the
09:15 open against 09:20 on the same days).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_lab.alphas101.backtest import bar_returns, positions, shift_pvalue, summarise, trades
from strategy_lab.alphas101.data import load_all, load_daily, minutes
from strategy_lab.alphas101.formulas import ALPHAS
from strategy_lab.alphas101.model import evaluate, last_known, net_pnl, threshold, vote
from strategy_lab.config import load_settings, load_strategy_config, root_path
from strategy_lab.run_alphas101 import alpha_signals, period_bounds

INTRADAY = ("75m", "25m")


def _block(job):
    """Signals, P&L and inverse P&L of every setup of one symbol and timeframe."""
    cfg, bars, bpd, tf, start = job
    ret = bar_returns(bars["open"].to_numpy(), bars["close"].to_numpy(), bpd)
    names, sig = [], []
    for n in ALPHAS:
        s, _ = alpha_signals(bars, cfg["timeframes"][tf]["rank_window"], n, cfg["rules"])
        for rule, x in (s or {}).items():
            names.append((n, rule))
            sig.append(x)
    live = bars.index >= start
    pos = [positions(x, bpd) * live for x in sig]
    cost = cfg["cost_round_trip"]
    return (names, np.column_stack(sig), np.column_stack([net_pnl(p, ret, cost, bpd) for p in pos])[live],
            np.column_stack([net_pnl(-p, ret, cost, bpd) for p in pos])[live], live)


def symbol_models(symbol: str, cfg: dict, data: dict, blocks: dict) -> list[dict]:
    m, cost, rows = cfg["model"], cfg["cost_round_trip"], []
    day_bars = data["day"][0]
    for either, top_n in product((False, True), (5, m["top_n"], 20)):
        votes = {}
        for tf, (_, sig, pnl, inv, live) in blocks.items():
            bars, bpd = data[tf]
            y0 = m["first_year"] if bpd == 1 else 2024 if symbol == "SENSEX" else 2023
            v = np.zeros(len(bars))
            # no intraday setup makes money after costs, so there the least bad ones vote
            v[live] = vote(sig[live], pnl, bars.index[live].year.to_numpy(), y0, top_n, either, inv, bpd == 1)
            votes[tf] = v, y0
        for level in (0.0, 0.3, 0.5):
            d = threshold(votes["day"][0], level)
            w = last_known(threshold(votes["week"][0], level), data["week"][0].index, day_bars.index)
            both = np.where(d == w, d, 0)
            combos = {"daily vote": (d, "day"), "weekly vote": (w, "day"), "daily + weekly agree": (both, "day"),
                      "daily + weekly agree, long only": (np.maximum(both, 0), "day")}
            for tf in INTRADAY:
                bars, bpd = data[tf]
                x = threshold(votes[tf][0], level)
                # yesterday's daily vote decides which side may trade today
                prev = np.r_[0, d[:-1]]
                side = pd.Series(prev, day_bars.index).reindex(bars.index.normalize()).fillna(0).to_numpy()
                combos[f"{tf} vote"] = x, tf
                combos[f"{tf} vote in daily direction"] = np.where(x == side, x, 0), tf
            for name, (s, tf) in combos.items():
                bars, bpd = data[tf]
                start = pd.Timestamp(f"{votes[tf][1]}-01-01")
                keep = bars.index >= start
                r = evaluate(s, bars, bpd, start, cost)
                ret = bar_returns(bars["open"].to_numpy(), bars["close"].to_numpy(), bpd)[keep]
                r["p_chance"] = shift_pvalue(positions(s, bpd)[keep], ret, bpd)
                rows.append({"symbol": symbol, "model": name, "sign": "learned" if either else "paper",
                             "top_n": top_n, "level": level, "from": start.year, **r})
    c = day_bars["close"][day_bars.index >= f"{m['first_year']}-01-01"]
    rows.append({"symbol": symbol, "model": "buy and hold (no dividends)", "from": m["first_year"],
                 "net_pct_yr": c.pct_change().sum() / ((c.index[-1] - c.index[0]).days / 365.25) * 100,
                 "sharpe": c.pct_change().mean() / c.pct_change().std() * np.sqrt(248)})
    return rows


def fill_check(symbol: str, raw: Path, cfg: dict, data: dict, block) -> list[dict]:
    """Same daily signals, same days: enter and exit at 09:15 or at 09:20."""
    names, sig, *_ = block
    daily, _ = data["day"]
    mins = minutes(raw, symbol, load_daily(raw, symbol))
    m, days = mins["open"].to_numpy().reshape(-1, 375), mins.index[::375].normalize()
    start, _ = period_bounds(cfg, symbol, 2)
    keep = days >= start
    idx = days[keep]
    yrs, rows = (idx[-1] - idx[0]).days / 365.25, []
    for (n, rule), s in zip(names, sig.T):
        pos = pd.Series(positions(s, 1), daily.index).reindex(idx).to_numpy()
        row = {"symbol": symbol, "alpha": n, "rule": rule}
        for label, minute in (("0915", 0), ("0920", 5)):
            px = m[keep, minute]
            r = summarise(trades(pos, bar_returns(px, px, 1), 1, cfg["cost_round_trip"]), yrs)
            row |= {f"win_{label}": r.get("win"), f"net_pct_yr_{label}": r.get("net_pct_yr"), "trades": r["trades"]}
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=root_path(load_settings()["paths"]["raw_dir"]))
    ap.add_argument("--out", type=Path, default=root_path(load_settings()["paths"]["reports_dir"]) / "alphas101")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = load_strategy_config("alphas101")
    tfs = ("week", "day", *INTRADAY)
    data = {s: load_all(a.raw, s, tfs) for s in cfg["symbols"]}
    keys = [(s, tf) for s in cfg["symbols"] for tf in tfs]
    jobs = [(cfg, *data[s][tf], tf, period_bounds(cfg, s, data[s][tf][1])[0]) for s, tf in keys]
    with ProcessPoolExecutor() as ex:
        blocks = dict(zip(keys, ex.map(_block, jobs)))
    models, fills = [], []
    for s in cfg["symbols"]:
        models += symbol_models(s, cfg, data[s], {tf: blocks[s, tf] for tf in tfs})
        fills += fill_check(s, a.raw, cfg, data[s], blocks[s, "day"])
    pd.DataFrame(models).to_csv(a.out / "models.csv", index=False)
    pd.DataFrame(fills).to_csv(a.out / "fills.csv", index=False)
    print(f"{len(models)} model rows, {len(fills)} fill rows -> {a.out}")


if __name__ == "__main__":
    main()
