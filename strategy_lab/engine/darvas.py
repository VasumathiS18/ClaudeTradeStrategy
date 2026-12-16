"""Strategy 3 - intraday Darvas box on NIFTY spot 3-min, filtered by the intraday trend regime,
traded with the ITM-1 weekly CE or PE. Signal logic is self-contained; only the generic option
trade mechanics come from engine/option_trade.py.

Bars      3-min spot bars labelled by close, with ATR = Wilder ATR(14) continuous across sessions
          and trend_regime (UP / DOWN / SIDEWAYS), both from regimes/intraday.py.
Box       Before bar i, try the last n = max_bars .. min_bars candles of the session (never before
          the bar after the previous breakout); the first (largest) n that qualifies is the box:
            top    = highest candle BODY (max of open, close) in the window
            bottom = lowest candle body (min of open, close)
            height = top - bottom <= k x ATR at bar i-1          (adaptive, no fixed width)
            touches: candles whose high >= top - tol x ATR (top) and whose low <= bottom + tol x ATR
            (bottom); each side needs >= min_touch. Wicks may extend beyond the box.
Breakout  bar i CLOSES above top -> up (CE); below bottom -> down (PE). The next box is built
          only from candles after bar i. Breakout close <= last_signal.
Regime    trend_regime of the last box candle (bar i-1, known before the breakout):
            with    up & UP, down & DOWN
            counter up & DOWN, down & UP
            neutral SIDEWAYS / warm-up
Confirm   C1 follow-through: within confirm_bars candles a close beyond the breakout candle's
             extreme (above its high for up) -> confirmed at that close;
          C2 retest-hold: within retest_bars candles a candle trades back to the box edge
             (low <= top + tol x ATR for up) and closes outside the box -> confirmed at that close.
          A close back inside the box first (or running out of candles) = failed, no trade.
Modes     which breakouts become entries, and when:
            ALL         every breakout, at the breakout close
            WITH        with-trend only, at the breakout close
            NO_CT       skip counter-trend
            ALL_C1/C2   every breakout, after confirmation
            CT_C1/C2    counter-trend after confirmation, others at the breakout close (user idea)
            CTONLY      counter-trend only, at the breakout close
            CTONLY_C1/C2 counter-trend only, after confirmation (isolates the idea)
Contract  ITM-1 at the entry minute (CE = ATM - step, PE = ATM + step), fixed for the trade.
"""
import numpy as np
import pandas as pd

from strategy_lab.engine.option_trade import simulate

ONE_MIN = pd.Timedelta(minutes=1)
MODES = ["ALL", "WITH", "NO_CT", "CTONLY", "ALL_C1", "ALL_C2", "CT_C1", "CT_C2", "CTONLY_C1", "CTONLY_C2"]


def breakouts(b: pd.DataFrame, k: float, min_touch: int, p: dict, last: pd.Timestamp) -> pd.DataFrame:
    """b: one session's 3-min bars with open/high/low/close/atr/trend_regime, labelled by close."""
    o, h, l, c, atr = (b[x].to_numpy(float) for x in ("open", "high", "low", "close", "atr"))
    bt, bb = np.maximum(o, c), np.minimum(o, c)
    reg = b["trend_regime"].to_numpy()
    t = b.index
    tol, n = p["touch_tol_atr"], len(c)
    rows, start = [], 0
    for i in range(p["min_bars"], n):
        if t[i] > last:
            break
        a = atr[i - 1]
        if not np.isfinite(a):
            continue
        box = None
        for nb in range(min(p["max_bars"], i - start), p["min_bars"] - 1, -1):
            j = i - nb
            top, bot = bt[j:i].max(), bb[j:i].min()
            if top - bot > k * a:
                continue
            tt, tb = int((h[j:i] >= top - tol * a).sum()), int((l[j:i] <= bot + tol * a).sum())
            if tt >= min_touch and tb >= min_touch:
                box = (j, top, bot, tt, tb)
                break
        if box is None:
            continue
        j, top, bot, tt, tb = box
        up, dn = c[i] > top, c[i] < bot
        if not (up or dn):
            continue
        r = reg[i - 1]
        rel = ("with" if (up and r == "UP") or (dn and r == "DOWN") else
               "counter" if (up and r == "DOWN") or (dn and r == "UP") else "neutral")
        conf = {}
        for name, m_max in (("C1", p["confirm_bars"]), ("C2", p["retest_bars"])):
            conf[name] = pd.NaT
            for m in range(i + 1, min(i + 1 + m_max, n)):
                if t[m] > last or (up and c[m] <= top) or (dn and c[m] >= bot):
                    break
                if name == "C1" and ((up and c[m] > h[i]) or (dn and c[m] < l[i])):
                    conf[name] = t[m]
                    break
                if name == "C2" and ((up and l[m] <= top + tol * a) or (dn and h[m] >= bot - tol * a)):
                    conf[name] = t[m]
                    break
        rows.append({"t_brk": t[i], "opt": "CE" if up else "PE", "spot": c[i], "box_top": top, "box_bot": bot,
                     "box_bars": i - j, "box_atr": (top - bot) / a, "touch_top": tt, "touch_bot": tb,
                     "regime": r, "rel": rel, "t_C1": conf["C1"], "t_C2": conf["C2"]})
        start = i + 1
    return pd.DataFrame(rows)


def entry_time(s: pd.Series, mode: str):
    """Entry signal time for breakout s under mode, or None if the mode skips it."""
    if mode == "ALL":
        return s["t_brk"]
    if mode == "WITH":
        return s["t_brk"] if s["rel"] == "with" else None
    if mode == "NO_CT":
        return s["t_brk"] if s["rel"] != "counter" else None
    if mode == "CTONLY":
        return s["t_brk"] if s["rel"] == "counter" else None
    cf = s["t_" + mode[-2:]]
    cf = None if pd.isna(cf) else cf
    if mode.startswith("ALL_"):
        return cf
    if mode.startswith("CTONLY_"):
        return cf if s["rel"] == "counter" else None
    return cf if s["rel"] == "counter" else s["t_brk"]        # CT_C1 / CT_C2


def candidates(b: pd.DataFrame, panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    p, var = cfg["params"], cfg["variants"]
    date = b.index[0].normalize()
    at = lambda hhmm: date + pd.Timedelta(hhmm + ":00")
    exit_ts = np.datetime64(at(p["exit_time"]))
    step = float(np.median(np.diff(np.sort(panel["strike"].unique()))))
    atm = panel[(panel["offset"] == 0) & (panel["opt"] == "CE")].groupby("ts")["strike"].last().sort_index()
    series = {kk: g.set_index("ts").sort_index() for kk, g in panel.groupby(["opt", "strike"])}
    slip = p["slippage_pts"]
    sims, rows = {}, []
    for k in var["height_atr"]:
        for mt in var["min_touch"]:
            box = f"H{k:.1f}_T{mt}"
            brk = breakouts(b, k, mt, p, at(p["last_signal"]))
            for n, s in brk.iterrows():
                for mode in var["modes"]:
                    te = entry_time(s, mode)
                    if te is None:
                        continue
                    a = atm.asof(te - ONE_MIN)
                    if not np.isfinite(a):
                        continue
                    strike = a - p["strike_itm"] * step if s["opt"] == "CE" else a + p["strike_itm"] * step
                    c = series.get((s["opt"], strike))
                    if c is None:
                        continue
                    ts = c.index.to_numpy()
                    fi = int(np.searchsorted(ts, np.datetime64(te)))
                    if fi >= len(ts):
                        continue
                    for ex, tp in var["exits"].items():
                        key = (s["opt"], strike, fi, ex)            # same entry -> same path
                        if key not in sims:
                            o, h, l = (c[x].to_numpy(float) for x in ("open", "high", "low"))
                            e = o[fi] + slip
                            x = simulate(o, h, l, ts, fi, e, p["stop_pct"], tp, exit_ts, var["tp_buckets"])
                            sims[key] = (e, pd.Timestamp(ts[x["xi"]]), x["px"] - (slip if x["market"] else 0.0),
                                         x["reason"], x["reach"])
                        e, xt, xp, why, reach = sims[key]
                        rows.append({"date": date, "box": box, "mode": mode, "exit": ex, "brk_no": n, **s.to_dict(),
                                     "t_sig": te, "strike": strike, "fill_time": pd.Timestamp(ts[fi]), "fill_px": e,
                                     "exit_time": xt, "exit_px": xp, "reason": why, "reach": reach})
    return pd.DataFrame(rows)
