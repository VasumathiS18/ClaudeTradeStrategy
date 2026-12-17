"""Signals on NIFTY 3-min spot; fills, per-leg SLs and exits on 1-min option bars.

Timing ("Next Minute"): a 3-min candle labelled S closes at T = S + 3 min; the order fills at the OPEN
of the 1-min bar T. Exits on a SuperTrend flip fill the same way; the square-off fills at the 15:14 open.
Leg SLs are checked on every 1-min bar from the fill bar up to (not including) the exit bar:
short PE -> bar high >= 1.25 x entry, long CE -> bar low <= 0.75 x entry; fill at the SL price,
or at the bar open when the bar opened through it. A leg stopped out closes alone.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy_lab.quantman import data as D
from strategy_lab.quantman import indicators as I
from strategy_lab.quantman.costs import leg_charges

ONE = pd.Timedelta(minutes=1)


def hm(day: pd.Timestamp, s: str) -> pd.Timestamp:
    return day + pd.Timedelta(s + ":00")


@dataclass
class Market:
    bars: pd.DataFrame          # 3-min candles with indicators, flags and entry-time features
    spot: pd.DataFrame          # 1-min spot
    cal: pd.Series              # day -> weekly expiry
    vix1: pd.DataFrame
    vixd: pd.DataFrame
    days: list                  # trading days inside the period
    gaps: D.Gaps


def prepare(cfg: dict) -> Market:
    gaps = D.Gaps()
    ic, ec = cfg["indicators"], cfg["entry"]
    spot = D.spot_1min(cfg)
    b = I.resample(spot, ic["timeframe_min"], cfg["data"]["session_open"])
    b = b.join(I.supertrend(b, ic["st_period"], ic["st_mult"]))
    b["rsi"] = I.rsi(b["close"], ic["rsi_period"])
    b = b.join(I.bollinger(b["close"], ic["bb_period"], ic["bb_std"]))

    # daily OHLC for pivots: official daily bars or built from 1-min; special sessions optionally skipped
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
    for col in ("R1", "P", "prev_high", "prev_low", "prev_close"):
        b[col] = piv_all[col].reindex(day).to_numpy()

    # entry-time features (all known at the signal candle's close)
    dopen = b.groupby(day)["open"].transform("first")
    b["day_open"] = dopen
    b["gap_pct"] = (dopen - b["prev_close"]) / b["prev_close"] * 100
    b["prev_range_pct"] = (b["prev_high"] - b["prev_low"]) / b["prev_close"] * 100
    b["dist_r1_pct"] = (b["close"] - b["R1"]) / b["R1"] * 100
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
    b["entry_sig"] = (b["close"] > b["st"]) & (b["rsi"] > ec["rsi_min"]) & ((b["close"] > b["R1"]) if ec["require_r1"] else True)
    b["exit_sig"] = b["close"] < b["st"]

    cal = D.expiries(cfg)
    vix1, vixd = D.vix_1min(cfg), D.vix_daily(cfg)
    lo, hi = pd.Timestamp(cfg["period"]["start"]), pd.Timestamp(cfg["period"]["end"])
    days = [d for d in D.sessions(cfg) if lo <= d <= hi]
    return Market(b, spot, cal, vix1, vixd, days, gaps)


def _price_at(g: pd.DataFrame, t: pd.Timestamp) -> tuple[float, bool]:
    """Open of bar t, else the close of the last bar before t (stale=True)."""
    if t in g.index:
        return float(g.at[t, "open"]), False
    prev = g.loc[:t - ONE]
    return (float(prev["close"].iloc[-1]), True) if len(prev) else (np.nan, True)


def _leg(cfg: dict, opt_bars: pd.DataFrame, side: str, T: pd.Timestamp, Tx: pd.Timestamp, gaps: D.Gaps, day) -> dict | None:
    cur = opt_bars[opt_bars["ts"] == T]
    if cur.empty:
        gaps.add(day, f"{side}_no_bar_at_entry", str(T.time()))
        return None
    k = (cur["open"] - cfg["legs"]["target_premium"]).abs().idxmin()
    strike, entry = float(cur.at[k, "strike"]), float(cur.at[k, "open"])
    if strike in (cur["strike"].min(), cur["strike"].max()):
        gaps.add(day, f"{side}_target_strike_at_band_edge", f"strike {strike:g} premium {entry:.1f}")
    g = opt_bars[opt_bars["strike"] == strike].set_index("ts")
    leg = cfg["legs"]["pe" if side == "PE" else "ce"]
    short = leg["side"] == "SELL"
    sl = entry * (1 + leg["sl_pct"]) if short else entry * (1 - leg["sl_pct"])
    win = g.loc[T:Tx - ONE]
    hit = win["high"] >= sl if short else win["low"] <= sl
    if hit.any():
        t_ex = hit.idxmax()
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
            "lots": leg["lots"], "sl": sl, "stale": stale,
            "mae_prem": float(path["high"].max() if short else path["low"].min()) if len(path) else np.nan}


def simulate(cfg: dict, m: Market, day: pd.Timestamp, i_sig: int, opt: pd.DataFrame | None = None) -> dict | None:
    """One trade from the signal candle at row i_sig of m.bars."""
    b = m.bars
    sig = b.iloc[i_sig]
    T = sig["close_time"]
    sq = hm(day, cfg["exit"]["square_off"])
    dayb = b[(b.index.normalize() == day)]
    after = dayb[(dayb.index > b.index[i_sig]) & dayb["exit_sig"] & (dayb["close_time"] <= sq)]
    Tx, reason = (after["close_time"].iloc[0], "SignalExit") if len(after) else (sq, "EOD")
    last_spot = m.spot.loc[day:day + pd.Timedelta(hours=23, minutes=59)].index.max()
    if Tx > last_spot:                                      # short special session
        Tx, reason = last_spot, "EOD"

    exp = m.cal.get(day, pd.NaT)
    if pd.isna(exp):                                        # special session: the next regular day's expiry
        exp = m.cal[m.cal.index > day].iloc[0]
    code = 1
    if cfg["legs"]["expiry_day_rule"] == "roll" and day == exp:
        exp, code = D.next_expiry(m.cal, day), 2
    opt = D.option_day(cfg, day, code) if opt is None else opt
    if opt.empty:
        m.gaps.add(day, f"no_option_data_WEEK{code}")
        return None
    legs = {}
    for side in ("PE", "CE"):
        lg = _leg(cfg, opt[opt["opt"] == side], side, T, Tx, m.gaps, day)
        if lg is None:
            return None
        legs[side] = lg

    lot = D.lot_size(cfg, exp) if cfg["legs"].get("lot_mode", "historical") == "historical" else int(cfg["legs"]["lot_mode"])
    slip = cfg["costs"]["slippage_pts"]
    out = {"Date": day.date(), "Weekday": day.day_name()[:3], "Expiry": exp.date(), "DTE": (exp - day).days,
           "Entry time": T.strftime("%H:%M"), "Lot size": lot, "Signal exit": reason}
    gross = net = charges = 0.0
    reasons = []
    for side, lg in legs.items():
        qty = lg["lots"] * lot
        sgn = -1 if lg["short"] else 1
        pnl = sgn * (lg["exit"] - lg["entry"]) * qty
        buy, sell = (lg["exit"] + slip, lg["entry"] - slip) if lg["short"] else (lg["entry"] + slip, lg["exit"] - slip)
        ch = leg_charges(cfg, day, buy, sell, qty)["total"] if cfg["costs"]["enabled"] else 0.0
        net_leg = (sell - buy) * qty - ch
        gross += pnl
        net += net_leg
        charges += ch
        reasons.append(lg["why"] or reason)
        out.update({f"{side} strike": lg["strike"], f"{side} entry": lg["entry"], f"{side} exit": round(lg["exit"], 2),
                    f"{side} exit time": lg["exit_time"].strftime("%H:%M"), f"{side} exit reason": lg["why"] or reason,
                    f"{side} lots": lg["lots"], f"{side} P&L": round(pnl, 2), f"{side} net P&L": round(net_leg, 2),
                    f"{side} worst prem": lg["mae_prem"]})
    t_last = max(lg["exit_time"] for lg in legs.values())
    out["Exit time(s)"] = " / ".join(sorted({lg["exit_time"].strftime("%H:%M") for lg in legs.values()}))
    out["Exit reason"] = "+".join(dict.fromkeys(reasons))
    out["Duration (min)"] = int((t_last - T) / ONE)
    out["Gross P&L"], out["Charges"], out["Net P&L"] = round(gross, 2), round(charges, 2), round(net, 2)
    out["Slippage"] = round(gross - net - charges, 2)
    out["Risk at SL"] = round(sum(lg["entry"] * cfg["legs"]["pe" if s == "PE" else "ce"]["sl_pct"] * lg["lots"] * lot
                                  for s, lg in legs.items()), 2)

    # spot context
    spot_in = float(m.spot.at[T, "open"]) if T in m.spot.index else float(sig["close"])
    path = m.spot.loc[T:t_last]
    out.update({"Spot at entry": round(spot_in, 2), "R1": round(sig["R1"], 2), "SuperTrend": round(sig["st"], 2),
                "RSI at entry": round(sig["rsi"], 2), "% gap at open": round(sig["gap_pct"], 3),
                "Spot dist above R1 (%)": round(sig["dist_r1_pct"], 3), "Spot dist above ST (%)": round(sig["dist_st_pct"], 3),
                "BB %b": round(sig["bb_pctb"], 3), "VIX": _vix(m, T, day),
                "Spot max up": round(float(path["high"].max() - spot_in), 1) if len(path) else np.nan,
                "Spot max down": round(float(spot_in - path["low"].min()), 1) if len(path) else np.nan,
                "Spot at exit": round(float(path["close"].iloc[-1]), 2) if len(path) else np.nan})
    for f in ("st_age", "dist_st_atr", "atr_pct", "day_move_pct", "body_atr", "range_atr", "rsi_chg",
              "r1_first_cross", "mins_from_open", "prev_range_pct"):
        out[f] = sig[f]
    out["_sig_ts"] = b.index[i_sig]
    return out


def _vix(m: Market, T, day) -> float:
    if len(m.vix1) and T in m.vix1.index:
        return round(float(m.vix1.at[T, "open"]), 2)
    if day in m.vixd.index:
        return round(float(m.vixd.at[day, "open"]), 2)
    return np.nan


def candidates(cfg: dict, m: Market, day: pd.Timestamp) -> pd.DataFrame:
    b = m.bars
    lo, hi = hm(day, cfg["entry"]["first_fill"]), hm(day, cfg["entry"]["last_fill"])
    sel = (b.index.normalize() == day) & b["entry_sig"] & (b["close_time"] >= lo) & (b["close_time"] <= hi)
    return b[sel]


def run(cfg: dict, m: Market, filt=None) -> pd.DataFrame:
    """Full backtest. `filt(row) -> bool` (entry-time features of a signal candle) blocks a signal; the day's
    next qualifying signal is then taken, as a live strategy with that rule would."""
    rows = []
    pos = {ts: i for i, ts in enumerate(m.bars.index)}
    for day in m.days:
        cand = candidates(cfg, m, day)
        if cand.empty:
            continue
        opt = D.option_day(cfg, day, 1)
        if opt.empty and cfg["legs"]["expiry_day_rule"] != "roll":
            m.gaps.add(day, "no_option_data_WEEK1", f"{len(cand)} signals lost")
            continue
        taken, free_from = 0, None
        for ts, row in cand.iterrows():
            if taken >= cfg["entry"]["max_trades_per_day"]:
                break
            if free_from is not None and row["close_time"] < free_from:
                continue
            if filt is not None and not filt(row, day, m):
                continue
            use = opt if (cfg["legs"]["expiry_day_rule"] != "roll" or m.cal.get(day) != day) else None
            tr = simulate(cfg, m, day, pos[ts], use)
            if tr is None:
                continue
            rows.append(tr)
            taken += 1
            free_from = pd.Timestamp(f"{tr['Date']} {tr['Exit time(s)'].split(' / ')[-1]}")
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t.insert(0, "T.Id", range(1, len(t) + 1))
    t["Cumulative P&L"] = t["Net P&L"].cumsum().round(2)
    t["Cumulative gross P&L"] = t["Gross P&L"].cumsum().round(2)
    t["Result"] = np.where(t["Gross P&L"] > 0, "Win", "Loss")
    return t
