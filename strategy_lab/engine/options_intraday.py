"""Intraday 3-min base-breakout backtest on the ITM-1 weekly call (option buying only).

Per trading day, using the 1-min option panel (ATM+-10 strikes, rolling weekly expiry):

Chart & contract
  The chart is the 3-min premium chart of one fixed call strike: ITM-1 (ATM - 1 step) at the
  09:15 open. When the ATM strike has moved >= reanchor_steps steps from the anchor's ATM at a
  3-min close, the chart switches to the new ITM-1 strike from the next bar. An open trade
  always stays on the strike it was bought in.

Signal (strategies/base_breakout.scan on that chart)
  bullish reversal candle whose low is the lowest of the 5 candles before it, >= 5 candles
  without a lower low, then a 3-min close above the base high. Signal time = that bar's close.
  Signals are a property of the chart; whether one is traded depends on the state below.

Trading state (one position or pending order at a time, <= max_trades fills a day)
  A signal is taken only if nothing is open or pending at its time, it passes the signal
  filter, and its bar closes between first_signal and last_signal.
  Entries: MKT = next 1-min open + slippage; Lx = buy limit at signal close x (1 - x),
  fills on the first 1-min bar whose low touches it, at min(open, limit); valid
  limit_valid_min minutes, never past last_signal; otherwise "missed".
Exits (checked on 1-min bars; stop before target when one bar touches both)
  stop      fill x (1 - stop_pct); a bar opening below it exits at that open
  A_hold    stop or time exit
  B         once the premium has traded >= +1R, stop = max(entry, 80% of the highest high
            since entry) — moves only up, based on bars before the current one
  C_kR      target at fill x (1 + k x stop_pct)
  D         stop = max(initial stop, chandelier of the 3-min chart: highest high(22) - 3 x ATR(22)),
            using 3-min bars that closed after the fill
  time      open of the exit_time bar (15:15)
  On the fill bar only the stop is checked (a limit fill bar's high may predate the fill).
Costs: slippage on market-type fills (market entry, stop, time exit), brokerage, STT, exchange,
SEBI, stamp, GST. Size = whole lots worth <= capital; skipped if one lot costs more.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy_lab.indicators.core import atr
from strategy_lab.indicators.options import chain_features
from strategy_lab.strategies.base_breakout import scan

TICK = 0.05
ONE_MIN = pd.Timedelta(minutes=1)


@dataclass
class Contract:
    ts: np.ndarray          # datetime64 minutes with data
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    chart: pd.DataFrame     # 3-min bars, index = bar start
    chand: pd.Series        # chandelier level known at each 3-min bar close (index = close time)


def _contract(m1: pd.DataFrame, p: dict, ch: dict) -> Contract:
    m1 = m1.dropna(subset=["open", "high", "low", "close"]).sort_index()
    day0 = m1.index[0].normalize() + pd.Timedelta("09:15:00")
    bars = m1.resample(f"{p['chart_min']}min", origin=day0, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    hh = bars["high"].rolling(ch["len"], min_periods=1).max()
    chand = (hh - ch["mult"] * atr(bars, ch["len"]))
    chand.index = bars.index + pd.Timedelta(minutes=p["chart_min"])
    return Contract(m1.index.to_numpy(), *(m1[k].to_numpy(float) for k in ("open", "high", "low", "close")),
                    chart=bars, chand=chand)


def costs(buy_px: float, sell_px: float, qty: int, chg: dict) -> float:
    b, s = buy_px * qty, sell_px * qty
    brok = 2 * chg["brokerage_per_order"]
    exch = chg["exchange_txn_pct"] * (b + s)
    sebi = chg["sebi_pct"] * (b + s)
    return brok + chg["stt_sell_pct"] * s + exch + sebi + chg["stamp_buy_pct"] * b + chg["gst_pct"] * (brok + exch + sebi)


def _exit(k: Contract, fi: int, e: float, mode: str, p: dict, exit_ts: np.datetime64) -> dict:
    """Simulate one trade from fill index fi at price e. Returns exit index/price/reason (pre-slippage)."""
    te = int(np.searchsorted(k.ts, exit_ts))           # first minute >= exit time
    o, h, l = k.o[fi:te], k.h[fi:te], k.l[fi:te]
    n = len(o)
    stop0 = e * (1 - p["stop_pct"])
    stop = np.full(n, stop0)
    tgt = np.inf
    if mode.startswith("C_"):
        tgt = e * (1 + int(mode[2]) * p["stop_pct"])
    elif mode.startswith("B_") and n > 1:
        hh = h.copy()
        hh[0] = -np.inf                                 # fill bar excluded
        prev_pk = np.concatenate([[-np.inf], np.maximum.accumulate(hh)[:-1]])
        stop = np.where(prev_pk >= e * (1 + p["stop_pct"]), np.maximum(e, (1 - p["stop_pct"]) * prev_pk), stop0)
    elif mode.startswith("D_") and n > 1:
        ch = k.chand[k.chand.index > pd.Timestamp(k.ts[fi])]       # bars that closed after the fill
        lvl = ch.reindex(pd.DatetimeIndex(k.ts[fi:te]), method="ffill").to_numpy()
        # a 3-min bar closing at T is known from minute T on (reindex ffill aligns exactly)
        lvl = np.where(np.isnan(lvl), -np.inf, lvl)
        stop = np.maximum(stop0, np.maximum.accumulate(lvl))

    hit_stop = l <= stop
    hit_tgt = h >= tgt
    hit_tgt[:1] = False
    ks = int(np.argmax(hit_stop)) if hit_stop.any() else n
    kt = int(np.argmax(hit_tgt)) if hit_tgt.any() else n
    if ks < n and ks <= kt:
        px = o[ks] if (ks > 0 and o[ks] <= stop[ks]) else stop[ks]
        reason = "stop" if stop[ks] <= stop0 + 1e-9 else ("breakeven" if abs(stop[ks] - e) < 1e-9 else "trail")
        xi, market = fi + ks, True
    elif kt < n:
        px = o[kt] if o[kt] >= tgt else tgt
        reason, xi, market = "target", fi + kt, False
    elif te < len(k.ts):
        px, reason, xi, market = k.o[te], "time", te, True
    else:
        px, reason, xi, market = k.c[-1], "data_end", len(k.ts) - 1, True
    mfe = (np.max(h[1:xi - fi + 1]) - e) / (p["stop_pct"] * e) if xi > fi else 0.0
    return {"xi": xi, "exit_px": float(px), "reason": reason, "market_exit": market, "mfe_R": float(mfe)}


def day_signals(day: pd.DataFrame, p: dict, ch: dict):
    """Returns (signals DataFrame, contracts dict strike -> Contract, chain features)."""
    ce = day[day["opt"] == "CE"]
    date = day["ts"].dt.normalize().iloc[0]
    strikes = np.sort(ce["strike"].unique())
    step = float(np.median(np.diff(strikes)))
    atm = ce[ce["offset"] == 0].groupby("ts")["strike"].last().sort_index()
    feats = chain_features(day)[["pcr", "spot_vs_open_bps", "spot"]]

    # chart anchors, decided at each 3-min close
    cm = p["chart_min"]
    starts = pd.date_range(date + pd.Timedelta("09:15:00"), date + pd.Timedelta("15:27:00"), freq=f"{cm}min")
    atm_close = atm.reindex(starts + pd.Timedelta(minutes=cm - 1), method="ffill").to_numpy()
    anchor_atm = atm.iloc[0]
    active = np.empty(len(starts))                    # anchor strike watched during each bar
    for b in range(len(starts)):
        active[b] = anchor_atm - p["strike_itm"] * step
        if np.isfinite(atm_close[b]) and abs(atm_close[b] - anchor_atm) >= p["reanchor_steps"] * step:
            anchor_atm = atm_close[b]
    active_s = pd.Series(active, index=starts)

    contracts, rows = {}, []
    lo = date + pd.Timedelta(p["first_signal"] + ":00")
    hi = date + pd.Timedelta(p["last_signal"] + ":00")
    for K in np.unique(active):
        sub = ce[ce["strike"] == K].set_index("ts")[["open", "high", "low", "close"]]
        if len(sub) < 30:
            continue
        k = _contract(sub, p, ch)
        contracts[K] = k
        s = scan(k.chart.reset_index(drop=True), p["base_min_bars"], p["decline_lookback"])
        if s.empty:
            continue
        s["bar"] = k.chart.index[s["sig_i"]]
        s["rev_time"] = k.chart.index[s["rev_i"]]
        s["t_sig"] = s["bar"] + pd.Timedelta(minutes=cm)
        s = s[(active_s.reindex(s["bar"]).to_numpy() == K) & (s["t_sig"] >= lo) & (s["t_sig"] <= hi)]
        s = s.assign(strike=K)
        rows.append(s)
    sig = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not sig.empty:
        sig = sig.sort_values("t_sig").reset_index(drop=True)
        f = feats.reindex(sig["t_sig"] - ONE_MIN, method="ffill")   # last completed minute
        sig["pcr"] = f["pcr"].to_numpy()
        sig["spot_vs_open_bps"] = f["spot_vs_open_bps"].to_numpy()
        sig["spot"] = f["spot"].to_numpy()
        sig["date"] = date
        sig["sig_id"] = [f"{date:%Y%m%d}-{i}" for i in range(len(sig))]
    return sig, contracts, feats


def run_day(day: pd.DataFrame, cfg: dict, chg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    p, var = cfg["params"], cfg["variants"]
    sig, contracts, _ = day_signals(day, p, var["chandelier"])
    if sig.empty:
        return sig, pd.DataFrame(), pd.DataFrame()
    date = sig["date"].iloc[0]
    exit_ts = np.datetime64(date + pd.Timedelta(p["exit_time"] + ":00"))
    last_sig = date + pd.Timedelta(p["last_signal"] + ":00")
    slip = p["slippage_pts"]

    # fill + exit per (signal, entry, exit): independent of which signals the state lets through
    sims = {}
    for r in sig.itertuples():
        k = contracts[r.strike]
        start = int(np.searchsorted(k.ts, np.datetime64(r.t_sig)))
        if start >= len(k.ts):
            continue
        for ev, disc in var["entries"].items():
            if disc == 0:
                fi, e, limit = start, k.o[start] + slip, np.nan
            else:
                limit = np.floor(r.sig_close * (1 - disc) / TICK) * TICK
                end_t = min(r.t_sig + pd.Timedelta(minutes=p["limit_valid_min"]), last_sig)
                ei = int(np.searchsorted(k.ts, np.datetime64(end_t)))
                touch = np.flatnonzero(k.l[start:ei] <= limit)
                if len(touch) == 0:
                    sims[(r.sig_id, ev)] = {"filled": False, "free_at": end_t, "limit": limit}
                    continue
                fi = start + int(touch[0])
                e = min(k.o[fi], limit)
            qty = int(p["capital"] // (e * p["lot_size"])) * p["lot_size"]
            base = {"filled": True, "fi": fi, "e": e, "limit": limit, "qty": qty}
            for ex in var["exits"]:
                x = _exit(k, fi, e, ex, p, exit_ts)
                sims[(r.sig_id, ev, ex)] = {**base, **x}
            sims[(r.sig_id, ev)] = base

    trades, orders = [], []
    for sf in var["signal_filters"]:
        ok = pd.Series(True, index=sig.index)
        if "pcr" in sf:
            ok &= ~(sig["pcr"] < p["pcr_low_threshold"])
        if "trend" in sf:
            ok &= sig["spot_vs_open_bps"] > 0
        for ev in var["entries"]:
            for ex in var["exits"]:
                free_at, fills = pd.Timestamp.min, 0
                for r in sig.itertuples():
                    o = {"date": date, "sig_id": r.sig_id, "filter": sf, "entry": ev, "exit": ex}
                    if fills >= p["max_trades_per_day"]:
                        orders.append({**o, "status": "max_trades"}); continue
                    if r.t_sig < free_at:
                        orders.append({**o, "status": "busy"}); continue
                    if not ok[r.Index]:
                        orders.append({**o, "status": "filtered"}); continue
                    base = sims.get((r.sig_id, ev))
                    if base is None:
                        continue
                    if not base["filled"]:
                        orders.append({**o, "status": "missed"})
                        free_at = base["free_at"]
                        continue
                    if base["qty"] == 0:
                        orders.append({**o, "status": "too_expensive"}); continue
                    x = sims[(r.sig_id, ev, ex)]
                    k = contracts[r.strike]
                    sell = x["exit_px"] - (slip if x["market_exit"] else 0.0)
                    qty, e = x["qty"], x["e"]
                    gross = (sell - e) * qty
                    cost = costs(e, sell, qty, chg)
                    trades.append({**o, "strike": r.strike, "t_sig": r.t_sig, "sig_close": r.sig_close,
                                   "pattern": r.pattern, "rev_time": r.rev_time, "base_high": r.base_high,
                                   "rev_low": r.rev_low, "pcr": r.pcr, "spot_vs_open_bps": r.spot_vs_open_bps,
                                   "limit": x["limit"], "fill_time": pd.Timestamp(k.ts[x["fi"]]), "fill_px": e,
                                   "exit_time": pd.Timestamp(k.ts[x["xi"]]), "exit_px": sell, "reason": x["reason"],
                                   "qty": qty, "gross": gross, "cost": cost, "net": gross - cost,
                                   "R_net": (gross - cost) / (p["stop_pct"] * e * qty), "mfe_R": x["mfe_R"]})
                    orders.append({**o, "status": "filled"})
                    fills += 1
                    free_at = pd.Timestamp(k.ts[x["xi"]]) + ONE_MIN
    return sig, pd.DataFrame(trades), pd.DataFrame(orders)
