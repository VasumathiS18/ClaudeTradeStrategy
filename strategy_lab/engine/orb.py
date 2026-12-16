"""Strategy 2 — opening range breakout / rejection on NIFTY spot, traded with the ITM-1 weekly option.

Box      high / low of the 1-min spot bars in the window (W1 09:15-09:29, W2 09:35-09:44).
Signals  on 3-min spot bars (labelled by close) that start after the window ends, close <= 14:45:
  BREAKOUT  close > box high -> CE; close < box low -> PE. After a breakout signal the side is
            disarmed until a 3-min bar closes back inside the box (then both sides re-arm).
  REVERSAL  bar trades above the box high but closes back inside -> PE;
            bar trades below the box low but closes back inside -> CE.
  BOTH      either rule (a bar is a breakout or a rejection, never both).
Contract ITM-1 at the signal minute: CE strike = ATM - step, PE strike = ATM + step (ATM = the
         panel's offset-0 strike of the last completed minute). Strike fixed for the trade.
Trade    buy at the next 1-min open + slippage; stop = fill x (1 - 20%), checked on 1-min bars
         (a bar opening below exits at its open); target = fill x (1 + TP) (none for HOLD); a bar
         touching both counts as the stop; on the fill bar only the stop is checked; time exit at
         the 15:15 open. One position at a time, max 3 fills a day.
TP reach For each trade the highest of the TP levels touched before its exit on the HOLD path
         (stop or 15:15) is recorded, so a trade is counted in exactly one reach bucket.
"""
import numpy as np
import pandas as pd

from strategy_lab.engine.options_intraday import costs

ONE_MIN = pd.Timedelta(minutes=1)


def box(spot1: pd.DataFrame, start: str, end: str) -> tuple[float, float]:
    hhmm = spot1.index.strftime("%H:%M")
    w = spot1[(hhmm >= start) & (hhmm <= end)]
    return (float(w["high"].max()), float(w["low"].min())) if len(w) else (np.nan, np.nan)


def signals(bars3: pd.DataFrame, hi: float, lo: float, after: pd.Timestamp, last: pd.Timestamp,
            mode: str) -> pd.DataFrame:
    """bars3: 3-min spot bars labelled by close time. Only bars whose start >= `after` count."""
    b = bars3[(bars3.index - pd.Timedelta(minutes=3) >= after) & (bars3.index <= last)]
    rows, armed = [], True
    for t, r in b.iterrows():
        inside = lo <= r["close"] <= hi
        side, kind = None, None
        if mode in ("BREAKOUT", "BOTH") and armed and not inside:
            side, kind = ("CE" if r["close"] > hi else "PE"), "breakout"
        elif mode in ("REVERSAL", "BOTH") and inside:
            if r["high"] > hi:
                side, kind = "PE", "rejection_high"
            elif r["low"] < lo:
                side, kind = "CE", "rejection_low"
        if kind == "breakout":
            armed = False
        if inside:
            armed = True
        if side:
            rows.append({"t_sig": t, "opt": side, "kind": kind, "spot": r["close"]})
    return pd.DataFrame(rows, columns=["t_sig", "opt", "kind", "spot"])


def simulate(o, h, l, ts, fi: int, e: float, stop_pct: float, tp: float | None,
             exit_ts: np.datetime64, levels) -> dict:
    te = int(np.searchsorted(ts, exit_ts))
    oo, hh, ll = o[fi:te], h[fi:te], l[fi:te]
    n = len(oo)
    stop = e * (1 - stop_pct)
    hit_s = ll <= stop
    ks = int(np.argmax(hit_s)) if hit_s.any() else n
    # highest TP level reached on the HOLD path (before the stop bar; the stop bar counts first)
    path_hi = hh[1:ks].max() if ks > 1 else -np.inf
    reach = max([lv for lv in levels if path_hi >= e * (1 + lv)], default=0.0)
    kt = n
    if tp is not None:
        hit_t = hh >= e * (1 + tp)
        hit_t[:1] = False
        kt = int(np.argmax(hit_t)) if hit_t.any() else n
    if ks < n and ks <= kt:
        px = oo[ks] if (ks > 0 and oo[ks] <= stop) else stop
        return {"xi": fi + ks, "px": px, "reason": "stop", "market": True, "reach": reach}
    if kt < n:
        tgt = e * (1 + tp)
        return {"xi": fi + kt, "px": oo[kt] if oo[kt] >= tgt else tgt, "reason": "target", "market": False,
                "reach": reach}
    if te < len(ts):
        return {"xi": te, "px": o[te], "reason": "time", "market": True, "reach": reach}
    return {"xi": len(ts) - 1, "px": o[-1], "reason": "data_end", "market": True, "reach": reach}


def candidates(spot1: pd.DataFrame, bars3: pd.DataFrame, panel: pd.DataFrame, cfg: dict,
               windows=None, modes=None) -> pd.DataFrame:
    """Every signal of the day with its simulated fill and exit for every exit variant (per unit,
    before sizing/costs). Which signals become trades is decided later by `select`."""
    p, var = cfg["params"], cfg["variants"]
    date = spot1.index[0].normalize()
    at = lambda hhmm: date + pd.Timedelta(hhmm + ":00")
    exit_ts = np.datetime64(at(p["exit_time"]))
    step = float(np.median(np.diff(np.sort(panel["strike"].unique()))))
    atm = panel[(panel["offset"] == 0) & (panel["opt"] == "CE")].groupby("ts")["strike"].last().sort_index()
    series = {k: g.set_index("ts").sort_index() for k, g in panel.groupby(["opt", "strike"])}
    slip = p["slippage_pts"]
    rows = []
    for wname, (ws, we) in p["windows"].items():
        if windows and wname not in windows:
            continue
        hi, lo = box(spot1, ws, we)
        if not np.isfinite(hi):
            continue
        for mode in var["modes"]:
            if modes and mode not in modes:
                continue
            sig = signals(bars3, hi, lo, at(we) + ONE_MIN, at(p["last_signal"]), mode)
            for n, s in sig.iterrows():
                a = atm.asof(s["t_sig"] - ONE_MIN)
                if not np.isfinite(a):
                    continue
                k = a - p["strike_itm"] * step if s["opt"] == "CE" else a + p["strike_itm"] * step
                c = series.get((s["opt"], k))
                if c is None:
                    continue
                ts = c.index.to_numpy()
                fi = int(np.searchsorted(ts, np.datetime64(s["t_sig"])))
                if fi >= len(ts):
                    continue
                o, h, l = (c[x].to_numpy(float) for x in ("open", "high", "low"))
                e = o[fi] + slip
                for ex, tp in var["exits"].items():
                    x = simulate(o, h, l, ts, fi, e, p["stop_pct"], tp, exit_ts, var["tp_buckets"])
                    rows.append({"date": date, "window": wname, "mode": mode, "exit": ex, "sig_no": n,
                                 "box_high": hi, "box_low": lo, "t_sig": s["t_sig"], "opt": s["opt"],
                                 "kind": s["kind"], "spot": s["spot"], "strike": k,
                                 "fill_time": pd.Timestamp(ts[fi]), "fill_px": e,
                                 "exit_time": pd.Timestamp(ts[x["xi"]]),
                                 "exit_px": x["px"] - (slip if x["market"] else 0.0),
                                 "reason": x["reason"], "reach": x["reach"]})
    return pd.DataFrame(rows)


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


def run_day(spot1: pd.DataFrame, bars3: pd.DataFrame, panel: pd.DataFrame, cfg: dict, chg: dict) -> pd.DataFrame:
    p = cfg["params"]
    c = candidates(spot1, bars3, panel, cfg)
    if c.empty:
        return c
    return size_and_cost(select(c, None, p["max_trades_per_day"]), p["capital"], p["lot_size"], chg, p["stop_pct"])
