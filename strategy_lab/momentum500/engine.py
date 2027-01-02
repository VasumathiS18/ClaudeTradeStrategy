"""Monthly rebalance of a long-only stock portfolio.

Nothing looks ahead: decisions use closes up to the last session of a month (weekly RSI: up to the last finished week),
and orders fill at the next session's open.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Market:
    """Sessions x stocks. Prices are adjusted for splits and bonuses; adjusted = traded price * factor. NaN = no trade that day."""
    dates: pd.DatetimeIndex
    symbols: list[str]
    open: np.ndarray
    close: np.ndarray
    factor: np.ndarray
    member: np.ndarray                                     # in the NIFTY 500 on that session
    bench: dict[str, np.ndarray] = field(default_factory=dict)
    cache: dict = field(default_factory=dict)

    def __post_init__(self):
        self.last = pd.DataFrame(self.close).ffill().to_numpy()                 # last known close
        week = self.dates.to_period("W-SUN").asi8
        ends = np.flatnonzero(np.diff(week))                                    # last session of each finished week
        friday = len(self.dates) and self.dates[-1].weekday() >= 4
        self.week_ends = np.append(ends, len(self.dates) - 1) if friday else ends

    def rsi(self, n: int) -> np.ndarray:
        if ("rsi", n) not in self.cache:
            self.cache["rsi", n] = rsi_table(self.last[self.week_ends], n)
        return self.cache["rsi", n]

    def rsi_at(self, n: int, i: int) -> np.ndarray:
        """Weekly RSI of the last week finished by the close of session i."""
        w = np.searchsorted(self.week_ends, i, side="right") - 1
        return self.rsi(n)[w] if w >= 0 else np.full(len(self.symbols), np.nan)

    def average(self, n: int) -> np.ndarray:
        if ("ma", n) not in self.cache:
            ma = pd.DataFrame(self.last).rolling(n, min_periods=n).mean().to_numpy()
            self.cache["ma", n] = ma
        return self.cache["ma", n]

    def index_below(self, n: int, i: int) -> bool:
        """NIFTY 50 closed session i below its n-day average. False while there are fewer than n closes."""
        x = self.bench["NIFTY 50"][max(i - n + 1, 0):i + 1]
        return len(x) == n and bool(x[-1] < x.mean())

    def price_on(self, day: pd.Timestamp) -> np.ndarray:
        """Last close on or before a calendar day."""
        i = self.dates.searchsorted(day, side="right") - 1
        return self.last[i] if i >= 0 else np.full(len(self.symbols), np.nan)


def rsi_table(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder RSI down each column; a column starts at its first price."""
    out = np.full(x.shape, np.nan)
    gain, loss = np.zeros(x.shape[1]), np.zeros(x.shape[1])
    seen = np.zeros(x.shape[1], int)
    for t in range(1, len(x)):
        d = x[t] - x[t - 1]
        ok = ~np.isnan(d)
        seen += ok
        up, dn = np.where(ok, np.maximum(d, 0), 0), np.where(ok, np.maximum(-d, 0), 0)
        seed = ok & (seen <= n)
        run = ok & (seen > n)
        gain = np.where(seed, gain + up / n, np.where(run, (gain * (n - 1) + up) / n, gain))
        loss = np.where(seed, loss + dn / n, np.where(run, (loss * (n - 1) + dn) / n, loss))
        ready = ok & (seen >= n)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[t] = np.where(ready, np.where(loss == 0, 100.0, 100 - 100 / (1 + gain / loss)), np.nan)
    return out


def screen(m: Market, p: dict, i: int, sold=()) -> dict:
    """Both entry filters at the close of session i, for every stock. ok = passes, order = best first. sold: stocks this portfolio sold earlier."""
    day, now = m.dates[i], m.last[i]
    far = m.price_on(day - pd.DateOffset(months=p["far_months"]))
    mid = m.price_on(day - pd.DateOffset(months=p["mid_months"]))
    near = m.price_on(day - pd.Timedelta(weeks=p["near_weeks"]))
    week = m.price_on(day - pd.Timedelta(weeks=1))
    rsi = m.rsi_at(p["rsi_len"], i)
    with np.errstate(invalid="ignore"):
        ret = now / far - 1
        steps = [mid / far - 1, near / mid - 1, now / near - 1]
        in_index = m.member[i] & ~np.isnan(m.close[i])
        strong = in_index & (rsi > p["rsi_min"])
        first = steps[0] > 0
        if p["first_up"] == "none":
            first[:] = True
        elif p["first_up"] == "new":
            first[list(sold)] = True
        ok = strong & first & ~np.isnan(ret) & (steps[1] > 0) & (steps[2] > 0)
        if p["last_week"] == "yes":
            ok &= now / week - 1 > 0
    key = ret if p["rank"] == "ret" else rsi
    if "lucky_dip" in p:                                   # control: any index stock, in random order (run.py only)
        ok, key = in_index, np.random.default_rng([p["lucky_dip"], i]).random(len(now))
    order = [int(s) for s in np.argsort(-np.where(ok, key, -np.inf), kind="stable") if ok[s]]
    return {"rsi": rsi, "ret": ret, "steps": steps, "ok": ok, "order": order, "in_index": int(in_index.sum()), "strong": int(strong.sum())}


def charge(c: dict | None, value: float, side: str) -> float:
    """Taxes and charges of one delivery order, in rupees."""
    if c is None:
        return 0.0
    fees = value * (c["exchange_pct"] + c["sebi_pct"]) / 100 + (c["dp_per_sale"] if side == "sell" else 0)
    return value * (c["stt_pct"] + (c["stamp_buy_pct"] if side == "buy" else 0)) / 100 + fees * (1 + c["gst_pct"] / 100)


def simulate(m: Market, p: dict, charges: dict) -> dict:
    """Trades, daily portfolio value and a record of every rebalance."""
    c, slip = charges if p["charges"] == "on" else None, p["slippage_pct"] / 100
    lo, hi = m.dates.searchsorted(pd.Timestamp(p["from"])), m.dates.searchsorted(pd.Timestamp(p["to"]), side="right")
    month = m.dates.to_period("M").asi8
    cash, held, trades, log = float(p["capital"]), {}, [], []
    value, invested = np.full(hi - lo, np.nan), np.zeros(hi - lo)
    selling: dict[int, tuple[str, dict]] = {}                                   # waiting for a session with a price
    fees = 0.0

    first = p["first_pct"] / 100 if p["add"] != "off" else 1                    # part of an equal share bought at the start

    def buy(s: int, i: int, room: float) -> dict | None:
        """Spend up to `room` rupees, charges included, at the open of session i."""
        nonlocal cash, fees
        px = m.open[i, s] * (1 + slip)
        traded = px / m.factor[i, s]                                            # rupees actually paid per share that day
        n = int(room / (traded * (1 + (charge(c, 1.0, "buy")))))
        if n < 1:
            return None
        cost = charge(c, n * traded, "buy")
        cash -= n * traded + cost
        fees += cost
        return {"i": i, "px": px, "qty": n / m.factor[i, s], "shares": n, "paid": traded, "spent": n * traded + cost}

    def sell(s: int, i: int, px: float, why: str, facts: dict):
        nonlocal cash, fees
        h = held.pop(s)
        out = px * (1 - slip)
        gross = h["qty"] * out
        cost = charge(c, gross, "sell")
        cash += gross - cost
        fees += cost
        trades.append({**h, "s": s, "i_out": i, "out": out, "why": why, **facts, "net": gross - cost - h["spent"]})

    for i in range(lo, hi):
        rebalance = i > 0 and (i == lo or month[i] != month[i - 1])
        entry = None
        if rebalance:
            k = i - 1                                                           # the last close known when deciding
            rsi = m.rsi_at(p["rsi_len"], k)
            ma = m.average(p["ma_len"])[k] if p["ma_len"] else None
            weak = [s for s in held if s not in selling and rsi[s] < p["rsi_exit"] and (ma is None or m.last[k, s] < ma[s])]
            weak.sort(key=lambda s: rsi[s])
            for s in weak[:p["max_exits"]]:
                selling[s] = ("RULE", {"rsi_out": float(rsi[s]), "ma_out": None if ma is None else float(ma[s]), "close_out": float(m.last[k, s])})
            entry = {"i": i, "weak": weak, "waiting": weak[p["max_exits"]:], "bought": [], "added": [], "sold": []}
        if i > lo:
            for s, h in held.items():
                if s in selling:
                    continue
                if p["stop_pct"] and m.last[i - 1, s] <= h["buy"] * (1 - p["stop_pct"] / 100):
                    selling[s] = ("STOP", {})
                elif p["left_index"] == "sell" and not m.member[i, s]:
                    selling[s] = ("LEFT", {})
        for s in [s for s in selling if s in held]:
            if not np.isnan(m.open[i, s]):
                why, facts = selling.pop(s)
                sell(s, i, m.open[i, s], why, facts)
                if entry:
                    entry["sold"].append(s)
        for s in [s for s in held if np.isnan(m.close[i:, s]).all()]:           # it never trades again: take the last price
            selling.pop(s, None)
            sell(s, i, m.last[i, s], "GONE", {})
        if rebalance:
            scan = screen(m, p, i - 1, {t["s"] for t in trades})
            entry.update(in_index=scan["in_index"], strong=scan["strong"], passed=len(scan["order"]), top=scan["order"][:30])
            total = cash + sum(h["qty"] * m.last[i - 1, s] for s, h in held.items())
            entry["paused"] = paused = p["pause"] == "on" and m.index_below(p["pause_len"], i - 1)
            ready = [(k, s) for k, s in enumerate(scan["order"], 1) if not paused and s not in held and not np.isnan(m.open[i, s]) and m.member[i, s]]
            for n_left, (rank, s) in zip(range(len(ready), 0, -1), ready):
                free = p["slots"] - len(held)
                if free <= 0:
                    break
                room = min(total / p["slots"] * first, cash / min(free, n_left))         # short of cash: this month's buys share it equally
                b = buy(s, i, room)
                if b is None:
                    continue
                held[s] = {"s": s, "i_in": i, "buy": b["px"], "qty": b["qty"], "shares": b["shares"], "paid": b["paid"], "spent": b["spent"], "buys": [b], "rank": rank,
                           "rsi_in": float(scan["rsi"][s]), "ret_in": float(scan["ret"][s]), "steps_in": [float(x[s]) for x in scan["steps"]]}
                entry["bought"].append(s)
            if p["add"] != "off" and not paused:                                # after the new stocks, with the cash they leave
                move = {s: m.last[i - 1, s] / h["buys"][-1]["px"] - 1 for s, h in held.items() if s not in entry["bought"]}
                due = [s for s, x in move.items() if len(held[s]["buys"]) <= p["add_max"] and s not in selling and s not in entry["weak"]
                       and m.member[i, s] and not np.isnan(m.open[i, s])
                       and (p["add"] != "down" and x >= p["add_step"] / 100 or p["add"] != "up" and x <= -p["add_step"] / 100)]
                for n_left, s in zip(range(len(due), 0, -1), due):
                    b, h = buy(s, i, min(total / p["slots"] * p["add_pct"] / 100, cash / n_left)), held[s]
                    if b is None:
                        continue
                    h["buy"] = (h["buy"] * h["qty"] + b["px"] * b["qty"]) / (h["qty"] + b["qty"])                # average price
                    h["qty"] += b["qty"]
                    h["spent"] += b["spent"]
                    h["buys"].append(b)
                    entry["added"].append(s)
            log.append({**entry, "held": len(held)})
        stock = sum(h["qty"] * m.last[i, s] for s, h in held.items())
        value[i - lo], invested[i - lo] = cash + stock, stock
    end = hi - 1
    still = [{**h, "i_out": None, "out": float(m.last[end, s]), "why": "OPEN", "net": h["qty"] * m.last[end, s] - h["spent"]} for s, h in held.items()]
    return {"lo": lo, "hi": hi, "value": value, "invested": invested, "trades": trades + still, "log": log, "fees": fees}


def growth(v: np.ndarray, days: int) -> float:
    """Yearly compound return."""
    return (v[-1] / v[0]) ** (365.25 / days) - 1 if days > 0 else 0.0


def deepest_fall(v: np.ndarray) -> tuple[float, int, int]:
    """(fall from a peak as a negative fraction, index of the peak, index of the low)."""
    top = np.maximum.accumulate(v)
    low = int(np.argmin(v / top))
    return float(v[low] / top[low] - 1), int(np.argmax(v[:low + 1])), low


def summary(m: Market, r: dict, p: dict) -> dict:
    """Headline numbers for the portfolio and each benchmark, overall, by calendar year and by half."""
    dates = m.dates[r["lo"]:r["hi"]]
    lines = {"strategy": np.append(p["capital"], r["value"])}
    for name, b in m.bench.items():
        lines[name] = b[r["lo"] - 1:r["hi"]] if r["lo"] else np.append(b[0], b[:r["hi"]])
    when = dates.insert(0, m.dates[max(r["lo"] - 1, 0)])
    out = {"years": [], "halves": []}
    for name, v in lines.items():
        fall, a, b = deepest_fall(v)
        day = v[1:] / v[:-1] - 1
        out[name] = {"total": v[-1] / v[0] - 1, "cagr": growth(v, (when[-1] - when[0]).days), "fall": fall, "fall_from": str(when[a].date()),
                     "fall_to": str(when[b].date()), "vol": float(day.std() * np.sqrt(252))}
    marks = [0] + [j for j in range(1, len(when)) if when[j].year != when[min(j + 1, len(when) - 1)].year] + [len(when) - 1]
    for a, b in zip(marks, marks[1:]):
        if b > a:
            out["years"].append({"year": int(when[b].year), **{n: v[b] / v[a] - 1 for n, v in lines.items()}})
    mid = len(when) // 2
    for a, b in ((0, mid), (mid, len(when) - 1)):
        out["halves"].append({"from": str(when[min(a + 1, b)].date()), "to": str(when[b].date()),
                              **{n: {"cagr": growth(v[a:b + 1], (when[b] - when[a]).days), "fall": deepest_fall(v[a:b + 1])[0]} for n, v in lines.items()}})
    done = [t for t in r["trades"] if t["why"] != "OPEN"]
    up, down = sum(t["net"] for t in done if t["net"] > 0), -sum(t["net"] for t in done if t["net"] <= 0)
    out["trades"] = {"closed": len(done), "open": len(r["trades"]) - len(done), "won": int(sum(t["net"] > 0 for t in done)), "factor": float(up / down) if down else None,
                     "days": float(np.mean([(m.dates[t["i_out"]] - m.dates[t["i_in"]]).days for t in done])) if done else None,
                     "added": sum(len(t["buys"]) - 1 for t in r["trades"]), "fees": float(r["fees"]), "invested": float(np.mean(r["invested"] / r["value"]))}
    return out
