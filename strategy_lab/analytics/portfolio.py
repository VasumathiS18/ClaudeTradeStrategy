"""Capital-scaled position sizing (user rule, 2026-12-15).

Start with `capital0` (Rs 2.5L). Before each trade:
  level  = the last `step` (Rs 50k) multiple reached by current capital, rounded DOWN
           (2.5L -> 2.5L, 2.99L -> 2.5L, 3.0L -> 3.0L; a fall to 2.45L -> 2.0L), never below `floor`
  deploy = pct (10%) x level             -> Rs 25k at 2.5L, Rs 30k at 3L, Rs 20k at 2L
  qty    = whole lots with premium x qty <= deploy (trade skipped if one lot costs more)
The stop stays 20% of the fill, so the risk per trade is 2% of the level.
Trades run one at a time in fill-time order; capital updates by each trade's net P&L after costs.
"""
import numpy as np
import pandas as pd

from strategy_lab.engine.options_intraday import costs


def level_of(capital: float, step: float, floor: float) -> float:
    return max(floor, np.floor(capital / step) * step)


def scaled(trades: pd.DataFrame, chg: dict, capital0: float = 250_000, pct: float = 0.10,
           step: float = 50_000, lot: int = 65, floor: float = 50_000, stop_pct: float = 0.20) -> pd.DataFrame:
    t = trades.sort_values("fill_time").reset_index(drop=True)
    cap = capital0
    rows = []
    for r in t.itertuples():
        lvl = level_of(cap, step, floor)
        deploy = pct * lvl
        qty = int(deploy // (r.fill_px * lot)) * lot
        if qty == 0:
            continue
        gross = (r.exit_px - r.fill_px) * qty
        cost = costs(r.fill_px, r.exit_px, qty, chg)
        net = gross - cost
        rows.append({**r._asdict(), "capital_before": cap, "level": lvl, "deploy": deploy, "qty": qty,
                     "gross": gross, "cost": cost, "net": net, "R_net": net / (stop_pct * r.fill_px * qty)})
        cap += net
    out = pd.DataFrame(rows).drop(columns="Index", errors="ignore")
    if len(out):
        out["capital_after"] = out["capital_before"] + out["net"]
    return out
