"""Generic intraday option-buying trade mechanics, shared by every strategy (no signal logic here).

simulate       one trade on 1-min bars of one contract: stop = fill x (1 - stop_pct), optional
               target = fill x (1 + tp); stop first when one bar touches both; on the fill bar only
               the stop is checked; a bar opening beyond the stop exits at its open; time exit at
               the exit_ts bar open. Also records the highest TP level touched on the hold path.
select         trading state: per (date, *keys) signals in time order, one position at a time,
               at most max_trades fills a day.
size_and_cost  whole lots worth <= deploy, real costs, net P&L and R.
"""
import numpy as np
import pandas as pd

from strategy_lab.engine.options_intraday import costs


def simulate(o, h, l, ts, fi: int, e: float, stop_pct: float, tp: float | None,
             exit_ts: np.datetime64, levels, be_at: float | None = None, be_lock: float = 0.0,
             trail: float | None = None) -> dict:
    """Optional stop management, from the highest high of bars BEFORE the current one (fill bar
    excluded, so no intra-bar look-ahead): once that peak >= fill x (1 + be_at) the stop moves up to
    fill x (1 + be_lock); with `trail` it then follows peak x (1 - trail). The stop only moves up."""
    te = int(np.searchsorted(ts, exit_ts))
    oo, hh, ll = o[fi:te], h[fi:te], l[fi:te]
    n = len(oo)
    stop0 = e * (1 - stop_pct)
    stop = np.full(n, stop0)
    if be_at is not None and n > 1:
        hx = hh.copy()
        hx[0] = -np.inf
        peak = np.concatenate([[-np.inf], np.maximum.accumulate(hx)[:-1]])
        on = peak >= e * (1 + be_at)
        lvl = np.where(on, e * (1 + be_lock), stop0)
        if trail is not None:
            lvl = np.where(on, np.maximum(lvl, peak * (1 - trail)), lvl)
        stop = np.maximum(stop0, np.maximum.accumulate(lvl))
    hit_s = ll <= stop
    ks = int(np.argmax(hit_s)) if hit_s.any() else n
    # highest TP level reached on the path before the stop bar (the stop bar counts first)
    path_hi = hh[1:ks].max() if ks > 1 else -np.inf
    reach = max([lv for lv in levels if path_hi >= e * (1 + lv)], default=0.0)
    kt = n
    if tp is not None:
        hit_t = hh >= e * (1 + tp)
        hit_t[:1] = False
        kt = int(np.argmax(hit_t)) if hit_t.any() else n
    if ks < n and ks <= kt:
        px = oo[ks] if (ks > 0 and oo[ks] <= stop[ks]) else stop[ks]
        why = "stop" if stop[ks] <= stop0 + 1e-9 else ("breakeven" if stop[ks] <= e * (1 + be_lock) + 1e-9 else "trail")
        return {"xi": fi + ks, "px": px, "reason": why, "market": True, "reach": reach}
    if kt < n:
        tgt = e * (1 + tp)
        return {"xi": fi + kt, "px": oo[kt] if oo[kt] >= tgt else tgt, "reason": "target", "market": False,
                "reach": reach}
    if te < len(ts):
        return {"xi": te, "px": o[te], "reason": "time", "market": True, "reach": reach}
    return {"xi": len(ts) - 1, "px": o[-1], "reason": "data_end", "market": True, "reach": reach}


def select(cand: pd.DataFrame, take: np.ndarray | None = None, max_trades: int = 3,
           keys: tuple = ("window", "mode", "exit")) -> pd.DataFrame:
    """Apply the trading state to candidates: signals in time order per (date, *keys);
    a signal is taken if `take` allows it, nothing is open at its time and < max_trades filled today."""
    c = cand.assign(_take=True if take is None else take).sort_values(
        [*keys, "date", "t_sig"], kind="stable")
    key = c[list(keys)].astype(str).agg("|".join, axis=1).str.cat(c["date"].astype(str), sep="|").to_numpy()
    t_sig = c["t_sig"].to_numpy()
    t_exit = c["exit_time"].to_numpy()
    ok = c["_take"].to_numpy()
    keep = np.zeros(len(c), dtype=bool)
    cur, free_at, fills = None, None, 0
    one = np.timedelta64(1, "m")
    for i in range(len(c)):
        if key[i] != cur:
            cur, free_at, fills = key[i], np.datetime64("1970-01-01"), 0
        if not ok[i] or fills >= max_trades or t_sig[i] < free_at:
            continue
        keep[i] = True
        fills += 1
        free_at = t_exit[i] + one
    return c[keep].drop(columns="_take")


def size_and_cost(tr: pd.DataFrame, deploy, lot: int, chg: dict, stop_pct: float = 0.20) -> pd.DataFrame:
    """Whole lots worth <= deploy (scalar or per-row array); trades needing more than one lot's
    budget get qty 0 and are dropped. Adds qty, gross, cost, net, R_net."""
    t = tr.copy()
    t["qty"] = (np.floor(np.asarray(deploy, float) / (t["fill_px"] * lot)) * lot).astype(int)
    t = t[t["qty"] > 0].copy()
    t["gross"] = (t["exit_px"] - t["fill_px"]) * t["qty"]
    t["cost"] = [costs(e, x, q, chg) for e, x, q in zip(t["fill_px"], t["exit_px"], t["qty"])]
    t["net"] = t["gross"] - t["cost"]
    t["R_net"] = t["net"] / (stop_pct * t["fill_px"] * t["qty"])
    return t
