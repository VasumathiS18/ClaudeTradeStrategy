"""Replay of the 09:35 box strategy on a data.Market.

Box     high / low of the 1-min NIFTY bars in the box window (09:35-09:44, i.e. the 09:35-09:45 candle).
Entry   a 3-min candle after the box closes above it -> buy CE, below it -> buy PE, at the next minute's open.
        One position at a time, `max_trades` a day, last entry at `last_entry`. `reentry` decides what counts as a signal
        after an exit: opposite = the other side as soon as a candle closes beyond it, the same side only on a fresh
        break (the `fresh_candles` candles before it did not close beyond that side); fresh = both sides need a fresh break;
        any = every close outside.
        `into` (pe, both, off): a candle that closes back in the box right after one that closed above it also buys a PE; both =
        the mirror case, from below, buys a CE.
        `trend` (later = from the day's 2nd trade, all = every trade, off): a CE only while the moving average of NIFTY's closes
        rises, a PE only while it falls, see ema_then_now(), and only if it moved at least `trend_min` % of NIFTY. A refused break is over: that side needs a fresh one.
Strike  nearest 50 to the signal close (halves up), then `strike_itm` strikes in the money.
Exit    nothing for the first `wait_min` minutes (`late_wait_min` if bought from `late_from`), unless sl_pct / tp_pct are set,
        or hold_tp_pct: a target that counts only in these minutes.
        CHECK     at the end of the wait the option is not up more than `check_pct` % on the buy price -> out at that minute's open.
        FALLBACK  later the option trades back down to buy price + `fallback_pct` % -> out at that level (or the open, if lower).
        RSI       RSI on `rsi_tf`-min NIFTY candles. A candle has to close at or beyond the arm level (the last one before the
                  check, or a later one); after that, RSI back inside the exit level -> out at that minute's open.
                  rsi_check: live = looked at every minute, the candle still forming counted as closed at the last 1-min
                  price, as on a live chart; close = only when a candle has closed.
        TIME      `square_off` open.
        In one minute: open price first, then stop, fallback, target (the worse outcome is assumed to come first).
Prices are integer paise. The buy price includes slippage; levels are rounded to the option tick of 0.05.
A trade is flagged `est` when its price comes from data.far_strikes, and `stale` = minutes the option price had not moved at the exit.
"""
import math

import numpy as np

from strategy_lab.box935.data import MINUTES, POINT, STEP, Market, atm

OPEN, HIGH, LOW, CLOSE = range(4)
TICK = 5                        # option tick in paise


def hm(s: str) -> int:
    """'HH:MM' -> minutes after 09:15."""
    h, m = s.split(":")
    return int(h) * 60 + int(m) - 555


def clock(t: int) -> str:
    return f"{(t + 555) // 60:02d}:{(t + 555) % 60:02d}"


def level(x: float) -> int:
    return math.floor(x / TICK + 0.5) * TICK


def averages(closes: list[int], n: int) -> list:
    """Wilder's (average rise, average fall) after each close: simple mean of the first n moves, then smoothed."""
    out, g, l = [None] * len(closes), 0.0, 0.0
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        u, v = (d, 0) if d > 0 else (0, -d)
        if i <= n:
            g += u
            l += v
            if i < n:
                continue
            g /= n
            l /= n
        else:
            g = (g * (n - 1) + u) / n
            l = (l * (n - 1) + v) / n
        out[i] = g, l
    return out


def rsi(closes: list[int], n: int) -> list:
    return [None if x is None else 100.0 if x[1] == 0 else 100 - 100 / (1 + x[0] / x[1]) for x in averages(closes, n)]


def rsi_readings(m: Market, tf: int, n: int) -> dict[str, list]:
    """{session: [(minute the candle has closed, RSI)]}, each list led by the last reading of the session before."""
    if (tf, n) in m.rsi:
        return m.rsi[tf, n]
    when, closes = [], []
    for d, mins, px in m.rsi_days:
        k = mins // tf
        end = np.flatnonzero(np.r_[k[1:] != k[:-1], True])          # last minute of each candle
        when += [(d, min((x + 1) * tf, MINUTES)) for x in k[end].tolist()]
        closes += px[end].tolist()
    out, before = {}, None
    for (d, t), v in zip(when, rsi(closes, n)):
        if d not in out:
            out[d] = [(0, before)]
        out[d].append((t, v))
        before = v
    m.rsi[tf, n] = out
    return out


def rsi_live(m: Market, tf: int, n: int) -> dict[str, list]:
    """{session: [RSI at each minute after 09:15]} as a chart shows it at that moment: the candle still forming counts as closed
    at the last 1-min price. When a candle ends this is its rsi_readings value (None for the very first)."""
    if (tf, n, "live") in m.rsi:
        return m.rsi[tf, n, "live"]
    size = [len(mins) for _, mins, _ in m.rsi_days]
    mins, px = (np.concatenate([x[k] for x in m.rsi_days]).astype(np.int64) for k in (1, 2))
    candle = np.repeat(np.arange(len(size)), size) * MINUTES + mins // tf
    new = np.r_[True, candle[1:] != candle[:-1]]
    closes, before = px[np.r_[new[1:], True]], np.cumsum(new) - 2    # before = number of the last finished candle, -1 = none
    g, l = np.array([x or (np.nan, np.nan) for x in averages(closes.tolist(), n)]).T
    move = px - closes[before]
    g, l = ((a[before] * (n - 1) + np.maximum(x, 0)) / n for a, x in ((g, move), (l, -move)))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(l == 0, 100.0, 100 - 100 / (1 + g / l))
    v[before < 0] = np.nan
    out, last = {}, np.nan
    for (d, *_), own, x in zip(m.rsi_days, np.split(mins, np.cumsum(size)[:-1]), np.split(v, np.cumsum(size)[:-1])):
        row = np.full(MINUTES + 1, np.nan)
        row[0], row[own + 1] = last, x
        row = row[np.maximum.accumulate(np.where(np.isnan(row), 0, np.arange(MINUTES + 1)))]      # a lost minute keeps the value before it
        out[d], last = [None if y != y else y for y in row.tolist()], row[-1]
    m.rsi[tf, n, "live"] = out
    return out


def ema_then_now(m: Market, tf: int, n: int, back: int) -> dict[str, dict]:
    """{session: {minute the candle has closed: (EMA `back` candles earlier or None, EMA)}} of NIFTY's tf-min closes. It runs on from
    session to session, as on a chart."""
    key = "ema", tf, n, back
    if key not in m.rsi:
        when, ema, out = [], [], {}
        for d, mins, px in m.rsi_days:
            k = mins // tf
            for j in np.flatnonzero(np.r_[k[1:] != k[:-1], True]).tolist():          # last minute of each candle
                when.append((d, min((int(k[j]) + 1) * tf, MINUTES)))
                ema.append(ema[-1] + (float(px[j]) - ema[-1]) * 2 / (n + 1) if ema else float(px[j]))
        for j, (d, t) in enumerate(when):
            out.setdefault(d, {})[t] = (ema[j - back] if j >= back else None, ema[j])
        m.rsi[key] = out
    return m.rsi[key]


def frozen(bars, t: int) -> int:
    """Minutes before t in which the option traded at one unchanged price."""
    n = 0
    while t - n - 1 > 0 and bars[t - n - 1][HIGH] == bars[t - n - 1][LOW] == bars[t - n - 2][CLOSE]:
        n += 1
    return n


def run_trade(p: dict, bars, est, side: str, t_sig: int, readings: list, live: list | None) -> dict | None:
    """Buy at the first bar at or after t_sig and walk minute by minute to the exit. live = RSI by minute, None = use closed candles only."""
    sq, slip = hm(p["square_off"]), p["slippage"] * POINT
    t0 = next((t for t in range(t_sig, sq) if bars[t][CLOSE] > 0), None)
    if t0 is None:
        return None
    raw = int(bars[t0][OPEN])
    buy = raw + slip
    wait = p["late_wait_min"] if t_sig >= hm(p["late_from"]) else p["wait_min"]
    need = level(buy * (1 + p["check_pct"] / 100))
    back = None if p["fallback_pct"] is None else level(buy * (1 + p["fallback_pct"] / 100))
    sl = None if p["sl_pct"] is None else level(buy * (1 - p["sl_pct"] / 100))
    tp = None if p["tp_pct"] is None else level(buy * (1 + p["tp_pct"] / 100))
    early = None if p["hold_tp_pct"] is None else level(buy * (1 + p["hold_tp_pct"] / 100))     # target for the hold only
    up = side == "CE"
    arm, leave = (p["ce_arm"], p["ce_exit"]) if up else (p["pe_arm"], p["pe_exit"])
    r = {"t_in": t0, "raw_in": raw, "buy": buy, "wait": wait, "t_chk": None, "px_chk": None, "need": need, "back": back, "sl": sl, "tp": tp, "early": early,
         "rsi_chk": None, "arm_t": None, "arm_v": None, "ext_t": None, "ext_v": None, "rsi_out": None,
         "hi": raw, "hi_t": t0, "lo": raw, "lo_t": t0}

    def done(t: int, px: int, why: str, inside: bool) -> dict:
        if px > r["hi"]:
            r.update(hi=px, hi_t=t)
        if px < r["lo"]:
            r.update(lo=px, lo_t=t)
        r.update(t_out=t, raw_out=int(px), why=why, inside=inside, est=t in est or t0 in est, stale=frozen(bars, t))
        return r

    def read(q: int) -> float | None:
        t, v = readings[q]
        if v is not None:
            if r["ext_v"] is None or (v > r["ext_v"] if up else v < r["ext_v"]):
                r.update(ext_t=t, ext_v=v)
            if r["arm_t"] is None and (v >= arm if up else v <= arm):
                r.update(arm_t=t, arm_v=v)
        r["rsi_out"] = v
        return v

    def turned(v: float | None) -> bool:
        return v is not None and (v < leave if up else v > leave)

    q, last = None, None
    for t in range(t0, MINUTES):
        o, h, l, c = (int(x) for x in bars[t])
        if c == 0:
            continue
        last = t
        soon = early is not None and t < t0 + wait and (tp is None or early < tp)
        if t >= sq:
            return done(t, o, "TIME", False)
        if t > t0:
            if sl is not None and o <= sl:
                return done(t, o, "SL", False)
            if soon and o >= early:
                return done(t, o, "EARLY", False)
            if tp is not None and o >= tp:
                return done(t, o, "TP", False)
        if t >= t0 + wait:
            out = False
            if q is None:                                  # the check at the end of the wait
                q = max(k for k, x in enumerate(readings) if x[0] <= t)
                r.update(t_chk=t, px_chk=o, rsi_chk=read(q))
                if o <= need:
                    return done(t, o, "CHECK", False)
            else:
                while q + 1 < len(readings) and readings[q + 1][0] <= t:
                    q += 1
                    armed = r["arm_t"] is not None
                    if turned(read(q)) and armed:
                        out = True
                if back is not None and o <= back:
                    return done(t, o, "FALLBACK", False)
            if live is not None:
                out = r["arm_t"] is not None and turned(live[t])
                r["rsi_out"] = live[t]
            if out:
                return done(t, o, "RSI", False)
        if sl is not None and l <= sl:
            return done(t, min(o, sl), "SL", True)
        if q is not None and back is not None and l <= back:
            return done(t, back, "FALLBACK", True)
        if soon and h >= early:
            return done(t, early, "EARLY", True)
        if tp is not None and h >= tp:
            return done(t, tp, "TP", True)
        if h > r["hi"]:
            r.update(hi=h, hi_t=t)
        if l < r["lo"]:
            r.update(lo=l, lo_t=t)
    return done(last, int(bars[last][CLOSE]), "DATA_END", True)


def simulate(m: Market, p: dict) -> dict:
    """{'trades': [...], 'days': [...]} for one checked parameter set (see check_params)."""
    tf, b0 = p["signal_tf"], hm(p["box_start"])
    b1 = b0 + p["box_minutes"]
    first = -(-b1 // tf) * tf                              # first candle that starts after the box is complete
    last_entry, sq, buf = hm(p["last_entry"]), hm(p["square_off"]), p["buffer_pts"] * POINT
    readings = rsi_readings(m, p["rsi_tf"], p["rsi_len"])
    live = rsi_live(m, p["rsi_tf"], p["rsi_len"]) if p["rsi_check"] == "live" else {}
    qty = p["lots"] * p["lot_size"]
    average = {} if p["trend"] == "off" else ema_then_now(m, tf, p["trend_ema"], p["trend_back"])
    trades, days = [], []
    for i, d in enumerate(m.dates):
        if not p["from"] <= d <= p["to"]:
            continue
        s, expiry = m.spot[i], m.expiry[i] == d
        hi, lo = int(s[b0:b1, HIGH].max()), int(s[b0:b1, LOW].min())
        size = (hi - lo) / POINT
        day = {"d": d, "hi": hi, "lo": lo, "n": 0, "note": "", "skip": []}    # skip = [minute, side] the moving average refused
        days.append(day)
        if (p["expiry_day"] == "skip" and expiry) or (p["expiry_day"] == "only" and not expiry):
            day["note"] = "expiry filter"
            continue
        if (p["box_min_pts"] is not None and size < p["box_min_pts"]) or (p["box_max_pts"] is not None and size > p["box_max_pts"]):
            day["note"] = "box size filter"
            continue
        used, refused = set(), None                        # sides that need a fresh break; last break the moving average refused
        free, broke = 0, False
        since = dict.fromkeys(("CE", "PE"), MINUTES)       # candles closed after the last one beyond that side
        for t in range(first + tf, MINUTES + 1, tf):       # t = minute the candle has closed = entry minute
            if t > last_entry or t >= sq or day["n"] >= p["max_trades"]:
                break
            c = int(s[t - 1, CLOSE])
            side = "CE" if c > hi + buf else "PE" if c < lo - buf else None
            away = since.get(side)
            since = {x: 0 if x == side else n + 1 for x, n in since.items()}
            back = False                                   # came back into the box
            if side is None and p["into"] != "off" and lo <= c <= hi and (day["n"] or p["into_from"] == "all"):
                before = int(s[t - tf - 1, CLOSE])
                side = "PE" if before > hi else "CE" if before < lo and p["into"] == "both" else None
                back, away = side is not None, MINUTES
            if side is None:
                continue
            fresh = away >= p["fresh_candles"]
            broke = True
            if t < free or p["sides"] not in ("both", side):
                continue
            if not (fresh or p["reentry"] == "any" or (p["reentry"] == "opposite" and side not in used)):
                continue
            ema = average.get(d, {}).get(t)
            wrong = ema and ema[0] is not None and ((ema[1] > ema[0]) != (side == "CE") or abs(ema[1] - ema[0]) < p["trend_min"] / 100 * c)
            if wrong and (day["n"] or p["trend"] == "all"):
                if refused != (t - tf, side):
                    day["skip"].append([t, side])
                refused = t, side
                if not back:
                    used.add(side)
                continue
            k = int(atm(c)) + (-1 if side == "CE" else 1) * p["strike_itm"] * STEP
            opts, est = m.options(i)
            bars = opts.get((side, k))
            r = None if bars is None else run_trade(p, bars, est.get((side, k), ()), side, t, readings[d], live.get(d))
            if r is None:
                day["note"] = "no option price"
                continue
            gross = (r["raw_out"] - r["raw_in"]) * qty / POINT
            costs = 2 * p["slippage"] * qty + p["charges"] * p["lots"]
            day["n"] += 1
            trades.append({"n": len(trades) + 1, "d": d, "k": day["n"], "side": side, "strike": k, "expiry": m.expiry[i],
                           "t_sig": t, "sig_close": c, "box_hi": hi, "box_lo": lo, "away": None if away >= MINUTES else away,
                           "into": back, "ema": ema and [x and round(x / POINT, 2) for x in ema], **r,
                           "gross": gross, "costs": costs, "net": gross - costs})
            used = {side}
            free = r["t_out"] + (1 if r["inside"] else 0)
        if not day["n"] and not day["note"]:
            day["note"] = "break not traded" if broke else "no close outside the box"
    return {"trades": trades, "days": days}
