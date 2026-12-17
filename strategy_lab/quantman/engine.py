"""Signals on NIFTY 3-min spot; fills, per-leg SLs and exits on 1-min option bars.

Timing ("Next Minute"): a 3-min candle labelled S closes at T = S + 3 min; the order fills at the OPEN
of the 1-min bar T. Exits on a SuperTrend flip fill the same way; the square-off fills at the 15:14 open.
Leg SLs are checked on every 1-min bar from the fill bar up to (not including) the exit bar:
short leg -> bar high >= (1 + sl) x entry, long leg -> bar low <= (1 - sl) x entry; fill at the SL price,
or at the bar open when the bar opened through it. A leg stopped out closes alone.

direction bull: entry Close > ST AND RSI > rsi_min AND Close > R1; exit Close < ST.
direction bear: entry Close < ST AND RSI < rsi_max AND Close < S1; exit Close > ST.
Optional: structural entry guards, conditional trailing exit, spot take-profit at the daily pivot P,
and entries at an arbitrary minute (stop-and-reverse).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy_lab.quantman import data as D
from strategy_lab.quantman import indicators as I
from strategy_lab.quantman.costs import leg_charges

ONE = pd.Timedelta(minutes=1)
DAY = pd.Timedelta(days=1)
SIDES = ("PE", "CE")


def hm(day: pd.Timestamp, s: str) -> pd.Timestamp:
    return day + pd.Timedelta(s + ":00")


def dirn(cfg: dict) -> int:
    return 1 if cfg["strategy"]["direction"] == "bull" else -1


@dataclass
class Market:
    bars: pd.DataFrame          # 3-min candles with indicators, flags and entry-time features
    spot: pd.DataFrame          # 1-min spot
    cal: pd.Series              # day -> weekly expiry
    vix1: pd.DataFrame
    vixd: pd.DataFrame
    days: list                  # trading days inside the period
    gaps: D.Gaps

    def day_bars(self, day: pd.Timestamp) -> pd.DataFrame:
        return self.bars.loc[day:day + DAY - ONE]


def prepare(cfg: dict) -> Market:
    gaps = D.Gaps()
    ic, ec = cfg["indicators"], cfg["entry"]
    spot = D.spot_1min(cfg)
    b = I.resample(spot, ic["timeframe_min"], cfg["data"]["session_open"])
    b = b.join(I.supertrend(b, ic["st_period"], ic["st_mult"]))
    b["st_tight"] = I.supertrend(b, ic["st_period"], cfg["exit"]["trail"]["tight_mult"])["st"]
    b["rsi"] = I.rsi(b["close"], ic["rsi_period"])
    b = b.join(I.bollinger(b["close"], ic["bb_period"], ic["bb_std"]))

    # daily OHLC for pivots: built from 1-min (Quantman match) or Dhan daily bars; special sessions optionally skipped
    if cfg["data"]["pivot_source"] == "daily":
        daily = D.daily_ohlc(cfg)
    else:
        g = spot.groupby(spot.index.normalize())
        daily = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                              "close": g["close"].last()})
    daily = daily[daily.index.isin(D.sessions(cfg))]
    if cfg["data"]["pivot_skip_special"]:
        daily = daily[~daily.index.isin(pd.to_datetime(sorted(D.SPECIAL_SESSIONS)))]
    piv = I.pivots(daily)
    day = b.index.normalize()
    piv_all = piv.reindex(pd.DatetimeIndex(sorted(set(day) | set(piv.index)))).ffill()  # special day -> last regular
    for col in ("R1", "R2", "S1", "S2", "P", "prev_high", "prev_low", "prev_close"):
        b[col] = piv_all[col].reindex(day).to_numpy()

    # entry-time features (all known at the signal candle's close)
    grp = b.groupby(day)
    dopen = grp["open"].transform("first")
    b["day_open"] = dopen
    b["first_close"] = grp["close"].transform("first")      # the 09:15 3-min candle
    b["first_low"] = grp["low"].transform("first")
    b["first_high"] = grp["high"].transform("first")
    b["first_red"] = b["first_close"] < dopen
    b["gap_pct"] = (dopen - b["prev_close"]) / b["prev_close"] * 100
    b["prev_range_pct"] = (b["prev_high"] - b["prev_low"]) / b["prev_close"] * 100
    b["dist_r1_pct"] = (b["close"] - b["R1"]) / b["R1"] * 100
    b["dist_s1_pct"] = (b["close"] - b["S1"]) / b["S1"] * 100
    b["dist_st_pct"] = (b["close"] - b["st"]) / b["close"] * 100
    b["dist_st_atr"] = (b["close"] - b["st"]) / b["atr"]
    b["atr_pct"] = b["atr"] / b["close"] * 100
    b["day_move_pct"] = (b["close"] - dopen) / dopen * 100
    b["body_atr"] = (b["close"] - b["open"]) / b["atr"]
    b["range_atr"] = (b["high"] - b["low"]) / b["atr"]
    b["rsi_chg"] = b["rsi"].diff()
    above = (b["close"] > b["R1"]).astype(int)
    b["r1_first_cross"] = (above.groupby(day).cumsum() == 1) & (above == 1)
    b["mins_from_open"] = (b["close_time"] - (day + pd.Timedelta(cfg["data"]["session_open"] + ":00"))) / ONE
    piv_ok = ec.get("require_pivot", ec.get("require_r1", True))
    b["entry_bull"] = (b["close"] > b["st"]) & (b["rsi"] > ec["rsi_min"]) & ((b["close"] > b["R1"]) if piv_ok else True)
    b["entry_bear"] = (b["close"] < b["st"]) & (b["rsi"] < ec["rsi_max"]) & ((b["close"] < b["S1"]) if piv_ok else True)
    b["exit_bull"] = b["close"] < b["st"]
    b["exit_bear"] = b["close"] > b["st"]

    # non-mirror bear setups (v3)
    su = cfg["setups"]
    pm = su["bear_pivot_mom"]
    tod = b.index.strftime("%H:%M")
    at_open = b["close_time"].dt.strftime("%H:%M") == cfg["guards"]["open_entry"]
    b["entry_bear_pivot_mom"] = ((b["close"] < b["st"]) & (b["close"] < b["P"]) & (b["rsi"] >= pm["rsi_lo"]) &
                                 (b["rsi"] <= pm["rsi_hi"]) & (b["st_dir"] == -1) & (b["st_age"] <= pm["st_age_max"]) &
                                 (~at_open | b["first_red"]))
    orb = su["bear_orb"]
    for mins, end in (("15", "09:30"), ("30", "09:45")):
        in_rng = pd.Series(tod < end, index=b.index)
        lo_rng = b["low"].where(in_rng).groupby(day).transform("min")
        b[f"orb{mins}_low"] = lo_rng
        b[f"entry_bear_orb{mins}"] = (~in_rng & (b["close"] < lo_rng) & (b["close"] < b["st"]) &
                                      (b["rsi"] < orb["rsi_hi"]) & (b["rsi"] > orb["rsi_lo"]))

    cal = D.expiries(cfg)
    vix1, vixd = D.vix_1min(cfg), D.vix_daily(cfg)
    lo, hi = pd.Timestamp(cfg["period"]["start"]), pd.Timestamp(cfg["period"]["end"])
    days = [d for d in D.sessions(cfg) if lo <= d <= hi]
    return Market(b, spot, cal, vix1, vixd, days, gaps)


def expiry_of(m: Market, day: pd.Timestamp) -> pd.Timestamp:
    exp = m.cal.get(day, pd.NaT)
    return m.cal[m.cal.index > day].iloc[0] if pd.isna(exp) else exp   # special session -> next regular day's


def _vix(m: Market, T, day) -> float:
    if len(m.vix1) and T in m.vix1.index:
        return round(float(m.vix1.at[T, "open"]), 2)
    if day in m.vixd.index:
        return round(float(m.vixd.at[day, "open"]), 2)
    return np.nan


def entry_features(row: pd.Series, day: pd.Timestamp, m: Market) -> dict:
    f = {k: row[k] for k in ("gap_pct", "rsi", "rsi_chg", "dist_r1_pct", "dist_s1_pct", "dist_st_pct", "dist_st_atr", "bb_pctb",
                             "atr_pct", "prev_range_pct", "day_move_pct", "body_atr", "range_atr", "st_age")}
    f.update({"entry_min": row["mins_from_open"], "entry_time": row["close_time"].strftime("%H:%M"),
              "vix": _vix(m, row["close_time"], day), "dte": (expiry_of(m, day) - day).days, "weekday": day.dayofweek,
              "r1_first_cross": bool(row["r1_first_cross"]), "first_red": bool(row["first_red"])})
    return f


def guard_blocks(cfg: dict, f: dict) -> str | None:
    """Structural entry guards (Experiment A / bear guards). Returns the first guard that blocks, else None."""
    g, d = cfg["guards"], dirn(cfg)
    for gid in g["active"]:
        if gid == "F1_EXHAUST" and f["st_age"] > g["st_age_max"]:
            return gid
        if gid == "F2_MIDDAY" and g["midday"][0] <= f["entry_time"] <= g["midday"][1]:
            return gid
        if gid == "F3_WEEKEND" and f["weekday"] >= 5:
            return gid
        if gid == "F4_GAP_RED" and f["entry_time"] == g["open_entry"]:
            if (d > 0 and (f["first_red"] or f["gap_pct"] >= g["gap_max_pct"])) or (d < 0 and not f["first_red"]):
                return gid
        if gid == "F5_DTE1" and f["dte"] == 1:
            return gid
    return None


def _price_at(g: pd.DataFrame, t: pd.Timestamp) -> tuple[float, bool]:
    """Open of bar t, else the close of the last bar before t (stale=True)."""
    if t in g.index:
        return float(g.at[t, "open"]), False
    prev = g.loc[:t - ONE]
    return (float(prev["close"].iloc[-1]), True) if len(prev) else (np.nan, True)


def pick_strike(cfg: dict, lc: dict, cur: pd.DataFrame, side: str, spot_in: float) -> float | None:
    mode, step = lc.get("strike", "premium"), cfg["legs"]["strike_step"]
    if mode == "premium":
        return float(cur.loc[(cur["open"] - cfg["legs"]["target_premium"]).abs().idxmin(), "strike"])
    atm = round(spot_in / step) * step
    k = {"atm": 0, "itm1": 1, "itm2": 2, "otm1": -1}[mode]       # ITM: CE lower strike, PE higher strike
    return float(atm - k * step if side == "CE" else atm + k * step)


def _leg(cfg: dict, lc: dict, opt_bars: pd.DataFrame, side: str, T: pd.Timestamp, Tx: pd.Timestamp, spot_in: float,
         gaps: D.Gaps, day) -> dict | None:
    cur = opt_bars[opt_bars["ts"] == T]
    if cur.empty:
        gaps.add(day, f"{side}_no_bar_at_entry", str(T.time()))
        return None
    strike = pick_strike(cfg, lc, cur, side, spot_in)
    row = cur[cur["strike"] == strike]
    if row.empty:
        gaps.add(day, f"{side}_strike_not_in_band", f"{strike:g} at {T.time()}")
        return None
    entry = float(row["open"].iloc[0])
    if lc.get("strike", "premium") == "premium" and strike in (cur["strike"].min(), cur["strike"].max()):
        gaps.add(day, f"{side}_target_strike_at_band_edge", f"strike {strike:g} premium {entry:.1f}")
    g = opt_bars[opt_bars["strike"] == strike].set_index("ts")
    short = lc["side"] == "SELL"
    sl = entry * (1 + lc["sl_pct"]) if short else entry * (1 - lc["sl_pct"])
    win = g.loc[T:Tx - ONE]
    hit = win["high"] >= sl if short else win["low"] <= sl
    t_sl = hit.idxmax() if hit.any() else None
    t_tp, tp = None, None
    if lc.get("tp_pct"):                                    # premium take-profit (limit order)
        tp = entry * (1 - lc["tp_pct"]) if short else entry * (1 + lc["tp_pct"])
        htp = win["low"] <= tp if short else win["high"] >= tp
        t_tp = htp.idxmax() if htp.any() else None
    if t_tp is not None and (t_sl is None or t_tp < t_sl):   # same bar as the SL -> SL first (conservative)
        o = float(win.at[t_tp, "open"])
        through = (o <= tp) if short else (o >= tp)
        t_ex, px, why, stale = t_tp, (o if (through and t_tp > T) else tp), f"{side}_TP", False
    elif t_sl is not None:
        t_ex = t_sl
        o = float(win.at[t_ex, "open"])
        gapped = (o >= sl) if short else (o <= sl)
        gap_fill = gapped and t_ex > T and cfg["legs"].get("sl_fill", "gap_open") == "gap_open"
        px, why, stale = (o if gap_fill else sl), f"{side}_SL", False
    else:
        t_ex = Tx
        px, stale = _price_at(g, Tx)
        why = None
        if stale:
            gaps.add(day, f"{side}_stale_exit_price", f"{strike:g} at {Tx.time()}")
    path = g.loc[T:t_ex]
    return {"strike": strike, "entry": entry, "exit": px, "exit_time": t_ex, "why": why, "short": short,
            "lots": lc["lots"], "sl": sl, "stale": stale,
            "mae_prem": float(path["high"].max() if short else path["low"].min()) if len(path) else np.nan}


def exit_time(cfg: dict, m: Market, day: pd.Timestamp, T: pd.Timestamp, spot_in: float, sig: pd.Series) -> tuple:
    """First exit after T: SuperTrend flip, conditional trailing, pivot take-profit, else square-off."""
    d = dirn(cfg)
    sq = hm(day, cfg["exit"]["square_off"])
    dayb = m.day_bars(day)
    after = dayb[(dayb["close_time"] > T) & (dayb["close_time"] <= sq)]
    ex = after["exit_bull" if d > 0 else "exit_bear"].to_numpy()
    trail = np.zeros(len(after), bool)
    tr = cfg["exit"]["trail"]
    if tr["mode"] != "none" and len(after):
        fav = (after["high"].cummax() - spot_in) if d > 0 else (spot_in - after["low"].cummin())
        thr = {"pts": tr["trigger_value"], "atr": tr["trigger_value"] * sig["atr"],
               "pct": tr["trigger_value"] / 100 * spot_in}[tr["trigger"]]
        armed = fav.to_numpy() >= thr
        if tr["mode"] == "st_tighten":
            tight = (after["close"] < after["st_tight"]) if d > 0 else (after["close"] > after["st_tight"])
        else:                                                    # breakeven floor on spot
            off = tr["breakeven_offset"]
            tight = (after["close"] < spot_in + off) if d > 0 else (after["close"] > spot_in - off)
        trail = armed & tight.to_numpy()
    hit = ex | trail
    if hit.any():
        k = int(np.argmax(hit))
        Tx, reason = after["close_time"].iloc[k], ("SignalExit" if ex[k] else "TrailExit")
    else:
        Tx, reason = sq, "EOD"
    last_spot = m.spot.loc[day:day + DAY - ONE].index.max()
    if Tx > last_spot:                                           # short special session
        Tx, reason = last_spot, "EOD"
    tp = cfg["exit"].get("tp_pivot")
    if tp:
        if tp in (True, "P"):
            lvl, name = sig["P"], "TP_P"
        elif d < 0:                                              # "S1S2": S1, or S2 if entered below S1
            lvl, name = (sig["S1"], "TP_S1") if spot_in > sig["S1"] else ((sig["S2"], "TP_S2") if spot_in > sig["S2"] else (np.nan, ""))
        else:
            lvl, name = (sig["R1"], "TP_R1") if spot_in < sig["R1"] else ((sig["R2"], "TP_R2") if spot_in < sig["R2"] else (np.nan, ""))
        path = m.spot.loc[T:Tx - ONE]
        if np.isfinite(lvl) and ((d < 0 and spot_in > lvl) or (d > 0 and spot_in < lvl)):
            touch = (path["low"] <= lvl) if d < 0 else (path["high"] >= lvl)
            if touch.any() and touch.idxmax() + ONE < Tx:
                Tx, reason = touch.idxmax() + ONE, name
    return Tx, reason


def simulate(cfg: dict, m: Market, day: pd.Timestamp, sig: pd.Series, T: pd.Timestamp | None = None,
             opt: pd.DataFrame | None = None) -> dict | None:
    """One trade from signal candle `sig` (a row of m.bars, name = candle start); fills at T (default: its close)."""
    T = sig["close_time"] if T is None else T
    d = dirn(cfg)
    spot_in = float(m.spot.at[T, "open"]) if T in m.spot.index else float(sig["close"])
    Tx, reason = exit_time(cfg, m, day, T, spot_in, sig)

    exp = expiry_of(m, day)
    code = 1
    if cfg["legs"]["expiry_day_rule"] == "roll" and day == m.cal.get(day):
        exp, code = D.next_expiry(m.cal, day), 2
    opt = D.option_day(cfg, day, code) if (opt is None or code == 2) else opt
    if opt.empty:
        m.gaps.add(day, f"no_option_data_WEEK{code}")
        return None
    legs = {}
    for side in SIDES:
        lc = cfg["legs"][side.lower()]
        if lc["lots"] <= 0:
            continue
        lg = _leg(cfg, lc, opt[opt["opt"] == side], side, T, Tx, spot_in, m.gaps, day)
        if lg is None:
            return None
        legs[side] = lg

    lot = D.lot_size(cfg, exp) if cfg["legs"].get("lot_mode", "historical") == "historical" else int(cfg["legs"]["lot_mode"])
    slip, mpct = cfg["costs"]["slippage_pts"], cfg["margin"]["short_pct_of_notional"]
    out = {"Direction": cfg["strategy"]["direction"], "Date": day.date(), "Weekday": day.day_name()[:3], "Expiry": exp.date(),
           "DTE": (exp - day).days, "Entry time": T.strftime("%H:%M"), "Lot size": lot, "Signal exit": reason}
    gross = net = charges = capital = 0.0
    reasons = []
    for side in SIDES:
        lg = legs.get(side)
        if lg is None:
            out.update({f"{side} side": "", f"{side} qty": 0, f"{side} P&L": 0.0, f"{side} net P&L": 0.0})
            continue
        qty = lg["lots"] * lot
        sgn = -1 if lg["short"] else 1
        pnl = sgn * (lg["exit"] - lg["entry"]) * qty
        buy, sell = (lg["exit"] + slip, lg["entry"] - slip) if lg["short"] else (lg["entry"] + slip, lg["exit"] - slip)
        ch = leg_charges(cfg, day, buy, sell, qty)["total"] if cfg["costs"]["enabled"] else 0.0
        net_leg = (sell - buy) * qty - ch
        gross += pnl
        net += net_leg
        charges += ch
        capital += mpct * spot_in * qty if lg["short"] else lg["entry"] * qty
        reasons.append(lg["why"] or reason)
        out.update({f"{side} side": "SELL" if lg["short"] else "BUY", f"{side} qty": qty, f"{side} strike": lg["strike"],
                    f"{side} moneyness": lg["strike"] - spot_in, f"{side} entry": lg["entry"], f"{side} exit": round(lg["exit"], 2),
                    f"{side} exit time": lg["exit_time"].strftime("%H:%M"), f"{side} exit reason": lg["why"] or reason,
                    f"{side} lots": lg["lots"], f"{side} P&L": round(pnl, 2), f"{side} net P&L": round(net_leg, 2),
                    f"{side} worst prem": lg["mae_prem"]})
    t_last = max(lg["exit_time"] for lg in legs.values())
    out["Exit time(s)"] = " / ".join(sorted({lg["exit_time"].strftime("%H:%M") for lg in legs.values()}))
    out["Exit reason"] = "+".join(dict.fromkeys(reasons))
    out["Duration (min)"] = int((t_last - T) / ONE)
    out["Gross P&L"], out["Charges"], out["Net P&L"] = round(gross, 2), round(charges, 2), round(net, 2)
    out["Slippage"] = round(gross - net - charges, 2)
    out["Gross Pts"], out["Net Pts"] = round(gross / lot, 3), round(net / lot, 3)
    out["Capital est"] = round(capital)
    out["Risk at SL"] = round(sum(lg["entry"] * cfg["legs"][s.lower()]["sl_pct"] * lg["lots"] * lot for s, lg in legs.items()), 2)

    path = m.spot.loc[T:t_last]
    up = float(path["high"].max() - spot_in) if len(path) else np.nan
    dn = float(spot_in - path["low"].min()) if len(path) else np.nan
    out.update({"Spot at entry": round(spot_in, 2), "R1": round(sig["R1"], 2), "S1": round(sig["S1"], 2), "P": round(sig["P"], 2),
                "SuperTrend": round(sig["st"], 2), "RSI at entry": round(sig["rsi"], 2), "% gap at open": round(sig["gap_pct"], 3),
                "Spot dist above R1 (%)": round(sig["dist_r1_pct"], 3), "Spot dist below S1 (%)": round(-sig["dist_s1_pct"], 3),
                "Spot dist above ST (%)": round(sig["dist_st_pct"], 3), "BB %b": round(sig["bb_pctb"], 3), "VIX": _vix(m, T, day),
                "Spot max up": round(up, 1), "Spot max down": round(dn, 1),
                "Spot MFE": round(up if d > 0 else dn, 1), "Spot MAE": round(dn if d > 0 else up, 1),
                "Spot at exit": round(float(path["close"].iloc[-1]), 2) if len(path) else np.nan})
    for f in ("st_age", "dist_st_atr", "atr_pct", "day_move_pct", "body_atr", "range_atr", "rsi_chg",
              "r1_first_cross", "mins_from_open", "prev_range_pct", "first_red"):
        out[f] = sig[f]
    out["_sig_ts"] = sig.name
    out["_exit_ts"] = t_last
    return out


def renet(t: pd.DataFrame, cfg: dict, slip: float) -> pd.Series:
    """Net P&L of the same trades at another slippage (fills and SL triggers unchanged)."""
    out = np.zeros(len(t))
    for side in SIDES:
        if f"{side} entry" not in t:
            continue
        has =t[f"{side} qty"].fillna(0) > 0
        e, x, q = t[f"{side} entry"].to_numpy(float), t[f"{side} exit"].to_numpy(float), t[f"{side} qty"].fillna(0).to_numpy(float)
        short = (t[f"{side} side"] == "SELL").to_numpy()
        buy = np.where(short, x + slip, e + slip)
        sell = np.where(short, e - slip, x - slip)
        ch = np.array([leg_charges(cfg, dd, b, s, qq)["total"] if h and cfg["costs"]["enabled"] else 0.0
                       for dd, b, s, qq, h in zip(t["Date"], buy, sell, q, has)])
        out += np.where(has, (sell - buy) * q - ch, 0.0)
    return pd.Series(out.round(2), index=t.index)


def candidates(cfg: dict, m: Market, day: pd.Timestamp) -> pd.DataFrame:
    b = m.day_bars(day)
    lo, hi = hm(day, cfg["entry"]["first_fill"]), hm(day, cfg["entry"]["last_fill"])
    setup = cfg["strategy"].get("setup", "st_rsi_pivot")
    col = ("entry_bull" if dirn(cfg) > 0 else "entry_bear") if setup == "st_rsi_pivot" else f"entry_{setup}"
    return b[b[col] & (b["close_time"] >= lo) & (b["close_time"] <= hi)]


def finish(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    t = t.reset_index(drop=True)
    t.insert(0, "T.Id", range(1, len(t) + 1))
    t["Cumulative P&L"] = t["Net P&L"].cumsum().round(2)
    t["Cumulative gross P&L"] = t["Gross P&L"].cumsum().round(2)
    t["Result"] = np.where(t["Net P&L"] > 0, "Win", "Loss")
    t["Result (gross)"] = np.where(t["Gross P&L"] > 0, "Win", "Loss")
    return t


def run(cfg: dict, m: Market, filt=None) -> pd.DataFrame:
    """Full backtest. Guards from cfg and `filt(row, day, m) -> bool keep` block a signal; the day's next
    qualifying signal is then taken, as a live strategy with that rule would."""
    rows = []
    for day in m.days:
        cand = candidates(cfg, m, day)
        if cand.empty:
            continue
        taken, free_from = 0, None
        for ts, row in cand.iterrows():
            if taken >= cfg["entry"]["max_trades_per_day"]:
                break
            if free_from is not None and row["close_time"] < free_from:
                continue
            if cfg["guards"]["active"] and guard_blocks(cfg, entry_features(row, day, m)):
                continue
            if filt is not None and not filt(row, day, m):
                continue
            tr = simulate(cfg, m, day, row)
            if tr is None:
                continue
            rows.append(tr)
            taken += 1
            free_from = tr["_exit_ts"]
    return finish(pd.DataFrame(rows))


def run_sar(cfg: dict, m: Market, bull: pd.DataFrame) -> pd.DataFrame:
    """Bull-trap stop-and-reverse: after a qualifying losing bull trade, enter cfg's (bear) legs at its final exit minute."""
    s, rows = cfg["sar"], []
    last = cfg["entry"]["last_fill"]
    for _, r in bull[bull["Net P&L"] < 0].iterrows():
        sl_exit = "SL" in r["Exit reason"]
        if r["Entry time"] > s["entry_before"] or not (r["Duration (min)"] <= s["max_duration"] or sl_exit):
            continue
        if r["Spot max up"] >= s["max_mfe"]:
            continue
        day, T = pd.Timestamp(r["Date"]), pd.Timestamp(r["_exit_ts"])
        if T > hm(day, last):
            continue
        dayb = m.day_bars(day)
        done = dayb[dayb["close_time"] <= T]
        if done.empty:
            continue
        c = done.iloc[-1]                                        # the exit candle (last completed at the bull exit)
        if not (c["close"] < c["R1"] and c["close"] < c["first_low"]):
            continue
        tr = simulate(cfg, m, day, c, T=T)
        if tr is not None:
            tr["Trigger T.Id"] = r["T.Id"]
            tr["Trigger loss"] = r["Net P&L"]
            rows.append(tr)
    return finish(pd.DataFrame(rows))
