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


def breakouts(b: pd.DataFrame, k: float, min_touch: int, p: dict, last: pd.Timestamp, poke: int = 0,
              margin: float = 0.0) -> pd.DataFrame:
    """b: one session's 3-min bars with open/high/low/close/atr/trend_regime (+ ema, rsi for the
    features), labelled by close. poke = candle bodies allowed to stick out of the box on each side.
    margin = a breakout close must be beyond the edge by > margin x ATR; a smaller close outside is a
    poke: no signal, the box stays and that candle becomes part of it."""
    o, h, l, c, atr = (b[x].to_numpy(float) for x in ("open", "high", "low", "close", "atr"))
    ema = b["ema"].to_numpy(float) if "ema" in b else np.full(len(c), np.nan)
    rsi = b["rsi"].to_numpy(float) if "rsi" in b else np.full(len(c), np.nan)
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
            top, bot = np.sort(bt[j:i])[-1 - poke], np.sort(bb[j:i])[poke]
            if top - bot > k * a:
                continue
            tt, tb = int((h[j:i] >= top - tol * a).sum()), int((l[j:i] <= bot + tol * a).sum())
            if tt >= min_touch and tb >= min_touch:
                box = (j, top, bot, tt, tb)
                break
        if box is None:
            continue
        j, top, bot, tt, tb = box
        up, dn = c[i] > top + margin * a, c[i] < bot - margin * a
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
        tracks = {f"{col}": float(b[col].iloc[i - 1]) for col in b.columns if col.startswith("ema_")}
        tracks.update({f"{col}_d3": float(b[col].iloc[i - 1] - b[col].iloc[max(i - 4, 0)])
                       for col in b.columns if col.startswith("ema_")})
        if "ema_9" in b and "ema_21" in b:   # fast-over-slow gap toward the trade, in ATR (0 = no track)
            tracks["track_gap_atr"] = (tracks["ema_9"] - tracks["ema_21"]) * (1 if up else -1) / a
        rows.append({**tracks, "close_prev": c[i - 1], "t_brk": t[i], "opt": "CE" if up else "PE", "spot": c[i],
                     "box_top": top, "box_bot": bot,
                     "box_bars": i - j, "box_atr": (top - bot) / a, "touch_top": tt, "touch_bot": tb,
                     "regime": r, "rel": rel, "t_C1": conf["C1"], "t_C2": conf["C2"],
                     **box_features(o, h, l, c, atr, ema, rsi, j, i, up)})
        start = i + 1
    return pd.DataFrame(rows)


def box_features(o, h, l, c, atr, ema, rsi, j: int, i: int, up: bool) -> dict:
    """Shape of the box j..i-1 and of breakout bar i (all known at bar i close), in ATR of bar i-1.
      body_mean_atr  average candle body in the box (small = indecision / dojis)
      doji_frac      share of box candles with body <= 0.25 ATR
      atr_ratio      ATR at the last box candle / ATR at the first (< 1 = volatility contracting)
      ema_in_box     EMA(20) at the last box candle lies inside the box's close range
      ema_cross      closes crossing the EMA inside the box (price balanced around the average)
      ema_slope_atr  EMA change across the box / ATR (flat ~ 0)
      rsi_end        RSI(14) at the last box candle
      brk_body_atr   breakout candle body / ATR (strong candle)
      brk_close_pos  where the breakout candle closes in its own range, toward the break (1 = at the extreme)
      impulse_atr    close move over the 10 candles before the box, signed toward the breakout
                     (> 0 = breakout continues the prior move)"""
    a = atr[i - 1]
    body = np.abs(c[j:i] - o[j:i])
    side = np.sign(c[j:i] - ema[j:i])
    rng = h[i] - l[i]
    pos = (c[i] - l[i]) / rng if up else (h[i] - c[i]) / rng if rng > 0 else 0.5
    j0 = max(j - 10, 0)
    imp = (c[j - 1] - c[j0]) / a if j > 0 else 0.0
    return {"body_mean_atr": body.mean() / a, "doji_frac": float((body <= 0.25 * atr[j:i]).mean()),
            "atr_ratio": a / atr[j] if atr[j] > 0 else np.nan,
            "ema_in_box": bool(c[j:i].min() <= ema[i - 1] <= c[j:i].max()),
            "ema_cross": int((np.diff(side) != 0).sum()), "ema_slope_atr": (ema[i - 1] - ema[j]) / a,
            "rsi_end": rsi[i - 1], "brk_body_atr": abs(c[i] - o[i]) / a, "brk_close_pos": pos,
            "impulse_atr": imp if up else -imp}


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


def _clv(c: float, h: float, l: float) -> float:
    return (c - l) / (h - l) if h > l else 0.5


def option_candle(series: dict, atm: pd.Series, b: pd.DataFrame, t_brk: pd.Timestamp, opt: str) -> dict:
    """How the ATM CE and PE candles closed on the breakout candle, next to the spot candle.

    opt_clv_dir   options close-location toward the trade: mean of CE close-location and (1 - PE close-location)
                  for a CE trade (mirror for PE); 1 = options closed at the extreme in the trade's direction
    clv_gap_dir   opt_clv_dir minus the spot candle's close-location toward the trade
    """
    nan = {"opt_clv_dir": np.nan, "clv_gap_dir": np.nan}
    t0 = t_brk - 3 * ONE_MIN                                  # bar labelled by close: 1-min bars t0 .. t_brk-1
    k = atm.asof(t0)
    if not np.isfinite(k) or t_brk not in b.index:
        return nan
    v = {}
    for side in ("CE", "PE"):
        g = series.get((side, k))
        if g is None:
            return nan
        g = g.loc[t0:t_brk - ONE_MIN]
        if len(g) == 0:
            return nan
        v[side] = _clv(g["close"].iloc[-1], g["high"].max(), g["low"].min())
    bull = (v["CE"] + 1 - v["PE"]) / 2
    r = b.loc[t_brk]
    sc = _clv(r["close"], r["high"], r["low"])
    o_dir, s_dir = (bull, sc) if opt == "CE" else (1 - bull, 1 - sc)
    return {"opt_clv_dir": o_dir, "clv_gap_dir": o_dir - s_dir}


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
    grid = [(k, mt, pk, mg) for k in var["height_atr"] for mt in var["min_touch"]
            for pk in var.get("poke", [0]) for mg in var.get("margin", [0.0])]
    for k, mt, pk, mg in grid:
            box = (f"H{k:.1f}_T{mt}" + (f"_P{pk}" if "poke" in var else "")
                   + (f"_M{mg:.2f}" if "margin" in var else ""))
            brk = breakouts(b, k, mt, p, at(p["last_signal"]), pk, mg)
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
                    # IV of the traded contract across the breakout candle (1-min bars t_brk-3 .. t_brk-1)
                    iv = c["iv"] if "iv" in c else None
                    iv_chg = (float(iv.asof(s["t_brk"] - ONE_MIN) - iv.asof(s["t_brk"] - 3 * ONE_MIN))
                              if iv is not None else np.nan)
                    oc = option_candle(series, atm, b, s["t_brk"], s["opt"])
                    for ex, tp in var["exits"].items():
                        key = (s["opt"], strike, fi, ex)            # same entry -> same path
                        if key not in sims:
                            o, h, l = (c[x].to_numpy(float) for x in ("open", "high", "low"))
                            e = o[fi] + slip
                            xp = tp if isinstance(tp, dict) else {"tp": tp}
                            x = simulate(o, h, l, ts, fi, e, p["stop_pct"], xp.get("tp"), exit_ts, var["tp_buckets"],
                                         xp.get("be_at"), xp.get("be_lock", 0.0), xp.get("trail"))
                            sims[key] = (e, pd.Timestamp(ts[x["xi"]]), x["px"] - (slip if x["market"] else 0.0),
                                         x["reason"], x["reach"])
                        e, xt, xp, why, reach = sims[key]
                        rows.append({"date": date, "box": box, "mode": mode, "exit": ex, "brk_no": n, **s.to_dict(),
                                     "iv_brk_chg": iv_chg, **oc, "t_sig": te, "strike": strike, "fill_time": pd.Timestamp(ts[fi]), "fill_px": e,
                                     "exit_time": xt, "exit_px": xp, "reason": why, "reach": reach})
    return pd.DataFrame(rows)
