"""Real portfolios the user keeps by hand: what was bought and sold, what it is worth, and what the rules say at the monthly rebalance.

Kept in my_portfolios.json in the data folder, outside the repository. Nothing here places an order.
"""
import json
import os
import shutil
import uuid
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_lab.momentum500.engine import Market, charge, screen
from strategy_lab.momentum500.scores import momentum

FILE = "my_portfolios.json"


class Refused(ValueError):
    """Something the user has to correct; the text is shown on the page."""


# ---------------------------------------------------------------- the saved file
def read(folder) -> list[dict]:
    path = Path(folder) / FILE
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))["portfolios"]
    except (ValueError, KeyError, TypeError):
        raise Refused(f"{path} cannot be read, so nothing was changed. The copy from before the last change is {path.name}.bak in the same folder.") from None


def write(folder, items: list[dict]) -> None:
    """Replace the file in one step and keep the version before it."""
    path = Path(folder) / FILE
    fresh = path.with_suffix(".new")
    with open(fresh, "w", encoding="utf-8") as f:
        json.dump({"portfolios": items}, f, indent=1, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    os.replace(fresh, path)


def number(x, name: str, whole: bool = False, top: float = 1e10):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise Refused(f"Enter a number for {name}.") from None
    if not 0 < v <= top or whole and v != int(v):
        raise Refused(f"{name[0].upper()}{name[1:]} must be {'a whole number ' if whole else ''}above 0.")
    return int(v) if whole else v


def change(g, ask: dict, today: date) -> str | None:
    """Carry out one change and save it. Returns the id of the portfolio to show."""
    do, items = ask["do"], read(g.folder)
    if do == "show":
        return ask.get("id")
    box = next((x for x in items if x["id"] == ask.get("id")), None)
    if do != "create" and box is None:
        raise Refused("That portfolio no longer exists.")
    if do in ("create", "edit"):
        name = " ".join(str(ask.get("name") or "").split())
        if not 0 < len(name) <= 40:
            raise Refused("Give the portfolio a name of at most 40 characters.")
        if any(x["name"].casefold() == name.casefold() and x is not box for x in items):
            raise Refused(f"You already have a portfolio called {name}.")
        new = {"name": name, "money": number(ask.get("money"), "the money for this portfolio"), "slots": number(ask.get("slots"), "the most stocks", True, 50)}
        if do == "create":
            box = {"id": uuid.uuid4().hex[:8], **new, "trades": []}
            items.append(box)
        else:
            box.update(new)
    elif do == "delete":
        items.remove(box)
        box = None
    elif do == "trade":
        box["trades"].append(new_trade(g, ask, today))
        check(g, box)
    elif do == "untrade":
        box["trades"] = [t for t in box["trades"] if t["id"] != ask["trade"]]
        check(g, box)
    else:
        raise KeyError(do)
    write(g.folder, items)
    return box and box["id"]


def new_trade(g, ask: dict, today: date) -> dict:
    m, side = g.market, ask["side"]
    s = str(ask.get("s") or "").strip().upper()
    s = latest(g, s)
    if s not in m.symbols:
        raise Refused(f"{s or 'The stock'} is not in the NIFTY 500 data. Use the NSE symbol, such as RELIANCE.")
    try:
        when = date.fromisoformat(str(ask.get("date")))
    except ValueError:
        raise Refused("Choose the date of the trade.") from None
    day = pd.Timestamp(when)
    if when > today:
        raise Refused("The date is in the future.")
    if day < m.dates[0]:
        raise Refused(f"Prices start on {m.dates[0].date()}.")
    if day <= m.dates[-1] and day not in m.dates or when.weekday() > 4 and day > m.dates[-1]:
        raise Refused(f"The market was closed on {when.day} {when:%b %Y}. Check the date.")
    if np.isnan(m.price_on(day)[m.symbols.index(s)]):
        raise Refused(f"{s} had no price yet on {when.day} {when:%b %Y}. Check the date.")
    if side not in ("buy", "sell"):
        raise KeyError(side)
    return {"id": uuid.uuid4().hex[:8], "side": side, "s": s, "date": str(when), "shares": number(ask.get("shares"), "the shares", True), "price": number(ask.get("price"), "the price")}


# ---------------------------------------------------------------- what is held
def latest(g, s: str) -> str:
    """Today's ticker of a stock that was saved under an older one."""
    return s if s in g.market.symbols else g.report.get("tickers", {}).get(s, s)


def actions(g, s: str) -> tuple[list, list]:
    """(share changes as (date, new shares per old share), other actions that an unadjusted holding does not show)."""
    table, m = g.report.get("actions"), g.market
    if table is None or s not in m.symbols:
        return [], []
    mine = table[table["j"] == m.symbols.index(s)]
    counts = (mine["kind"] == "split/bonus") | (mine["kind"] == "manual") & mine["purpose"].str.contains("consolidation|split|bonus", case=False)
    return [(a.date, 1 / a.factor) for a in mine[counts].itertuples()], [(a.date, "rights" if a.kind == "rights" else "demerger") for a in mine[~counts].itertuples()]


def replay(trades: list[dict], splits: list, upto: str = "9999") -> dict:
    """Shares, their cost and the profit already taken, at average cost, in real shares after every split and bonus."""
    steps = [(d, 0, k) for d, k in splits] + [(t["date"], 1 if t["side"] == "buy" else 2, t) for t in trades]
    qty, cost, taken, since = 0, 0.0, 0.0, None
    for d, kind, x in sorted((x for x in steps if x[0] <= upto), key=lambda x: x[:2]):
        if kind == 0:
            qty = int(qty * x + 1e-6)                                           # part shares are paid out in cash
        elif kind == 1:
            since = since if qty else d
            qty, cost = qty + x["shares"], cost + x["shares"] * x["price"]
        else:
            if x["shares"] > qty:
                raise Refused(f"{x['s']}: {x['shares']} shares sold on {d}, but only {qty} were held then.")
            part = cost * x["shares"] / qty
            qty, cost, taken = qty - x["shares"], cost - part, taken + x["shares"] * x["price"] - part
    return {"qty": qty, "cost": cost, "taken": taken, "since": since}


def by_stock(g, box: dict) -> dict:
    out = {}
    for t in box["trades"]:
        out.setdefault(latest(g, t["s"]), []).append(t)
    return out


def check(g, box: dict) -> None:
    for s, trades in by_stock(g, box).items():
        replay(trades, actions(g, s)[0])


def month_end(m: Market, today: date) -> int:
    """The last session of the newest month that is over: the close a rebalance is decided on. -1 if there is none."""
    last = m.dates[-1]
    over = (last + pd.offsets.BDay(1)).to_period("M")
    if pd.Timestamp(today).to_period("M") > last.to_period("M") and (last + pd.offsets.BDay(3)).to_period("M") > last.to_period("M"):
        over = last.to_period("M") + 1                                          # the month ended on a holiday
    return int(np.flatnonzero(m.dates.to_period("M") < over)[-1]) if (m.dates.to_period("M") < over).any() else -1


# ---------------------------------------------------------------- what the page shows
def known_by(m: Market, i: int) -> Market:
    """The market as it looked at the close of session i, so that later prices never change a check that was already shown."""
    if i == len(m.dates) - 1:
        return m
    if ("cut", i) not in m.cache:
        n = i + 1
        m.cache["cut", i] = Market(m.dates[:n], m.symbols, m.open[:n], m.close[:n], m.factor[:n], m.member[:n], {k: v[:n] for k, v in m.bench.items()})
    return m.cache["cut", i]


def nice(d: str) -> str:
    x = date.fromisoformat(d)
    return f"{x.day} {x:%b %Y}"


def n2(x, d: int = 2):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def view(g, box: dict, p: dict, cfg: dict, today: date) -> dict:
    m, end = g.market, len(g.market.dates) - 1
    newest, groups = str(m.dates[end].date()), by_stock(g, box)
    col = {s: j for j, s in enumerate(m.symbols)}
    rsi, ma = m.rsi_at(p["rsi_len"], end), m.average(p["ma_len"])[end] if p["ma_len"] else None
    price = lambda s, i: m.last[i, col[s]] / m.factor[i, col[s]]
    rows, state = [], {}
    for s, trades in groups.items():
        splits, others = actions(g, s)
        h = state[s] = replay(trades, splits)
        if not h["qty"]:
            continue
        avg, known, notes = h["cost"] / h["qty"], s in col and h["since"] <= newest, []
        px = price(s, end) if known else avg
        if s not in col:
            notes.append("No prices for this name, so it is counted at what you paid")
        elif not known:
            notes.append("Bought after the newest prices, so it is counted at what you paid")
        elif np.isnan(m.close[end, col[s]]):
            notes.append("No trade on the last day; the last known price is used")
        notes += [f"Demerger on {nice(d)}: shares of the new company are not counted here, so the profit looks lower than it is" if k == "demerger" else f"Rights issue on {nice(d)}: add any shares you took up as a buy"
                  for d, k in others if d > h["since"]]
        notes += [f"Shares and average price include the split or bonus of {nice(d)}" for d in sorted({d for d, _ in splits if d > h["since"]})]
        row = {"s": s, "since": h["since"], "shares": h["qty"], "avg": n2(avg), "cost": n2(h["cost"]), "price": n2(px), "value": n2(px * h["qty"]), "profit": n2(px * h["qty"] - h["cost"]), "notes": notes,
               "rsi": None, "ma": None, "low": False, "under": False, "now": None}
        if s in col:
            j = col[s]
            row |= {"rsi": n2(rsi[j], 1), "ma": None if ma is None else n2(ma[j] / m.factor[end, j]), "low": bool(rsi[j] < p["rsi_exit"]), "under": ma is None or bool(m.last[end, j] < ma[j])}
            if p["stop_pct"] and known and px <= avg * (1 - p["stop_pct"] / 100):
                row["now"] = f"Stop-loss of {p['stop_pct']:g}% met: sell at the next open"
            elif p["left_index"] == "sell" and not m.member[end, j]:
                row["now"] = "Left the NIFTY 500: sell at the next open"
            elif not m.member[end, j]:
                notes.append("No longer in the NIFTY 500")
        rows.append(row)
    rows.sort(key=lambda x: -x["value"])
    bought, sold = (sum(t["shares"] * t["price"] for t in box["trades"] if t["side"] == side) for side in ("buy", "sell"))
    value, taken, free = sum(x["value"] for x in rows), sum(h["taken"] for h in state.values()), box["money"] - bought + sold
    return {**{k: box[k] for k in ("id", "name", "money", "slots")}, "date": newest, "rows": rows, "value": n2(value), "taken": n2(taken), "profit": n2(taken + sum(x["profit"] for x in rows)),
            "cash": n2(free), "total": n2(free + value), "plan": plan(g, box, p, cfg, today, groups, state, {x["s"]: x for x in rows}, free, free + value),
            "months": months(g, box, groups), "trades": [listed(g, t) for t in sorted(box["trades"], key=lambda t: t["date"], reverse=True)]}


def listed(g, t: dict) -> dict:
    """A saved trade, with a warning when its price is far from that day's close."""
    m, s, note, day = g.market, latest(g, t["s"]), "", pd.Timestamp(t["date"])
    if s in m.symbols and day in m.dates:
        i, j = m.dates.get_loc(day), m.symbols.index(s)
        close = m.close[i, j] / m.factor[i, j]
        if abs(t["price"] / close - 1) > 0.2:
            note = f"That day's close was {close:,.2f}. Check the price."
    return {**t, "s": s, "note": note}


def plan(g, box: dict, p: dict, cfg: dict, today: date, groups: dict, state: dict, held: dict, free: float, total: float) -> dict:
    """The monthly rebalance. Judged on the last close of the newest finished month for stocks held then; a portfolio started later gets a preview on the newest close."""
    m, end, k = g.market, len(g.market.dates) - 1, month_end(g.market, today)
    col = {s: j for j, s in enumerate(m.symbols)}
    at = {s for s, t in groups.items() if k >= 0 and s in col and replay(t, actions(g, s)[0], str(m.dates[k].date()))["qty"]}
    due = bool(at)
    i = k if due else end
    pool = at if due else {s for s in held if s in col}
    then = known_by(m, i)
    rsi, ma = then.rsi_at(p["rsi_len"], i), then.average(p["ma_len"])[i] if p["ma_len"] else None
    weak = sorted((s for s in pool if rsi[col[s]] < p["rsi_exit"] and (ma is None or m.last[i, col[s]] < ma[col[s]])), key=lambda s: rsi[col[s]])
    gone = [s for s in weak if s not in held]
    open_ = [s for s in weak if s in held and not held[s]["now"]]
    left = max(p["max_exits"] - len(gone), 0)
    must = [s for s in held if held[s]["now"]]                                  # stop-loss or left the index: outside the limit
    line = lambda s: {"s": s, "rsi": n2(rsi[col[s]], 1), "close": n2(m.last[i, col[s]] / m.factor[i, col[s]]), "ma": None if ma is None else n2(ma[col[s]] / m.factor[i, col[s]]),
                      "shares": held[s]["shares"] if s in held else 0, "value": held[s]["value"] if s in held else 0}
    sell, wait = open_[:left], open_[left:]

    c, slip = cfg["charges"] if p["charges"] == "on" else None, p["slippage_pct"] / 100
    places = box["slots"] - len(held) + len(sell) + len(must)
    money = max(free + sum(held[s]["value"] for s in sell + must), 0)
    scan, paused, buys = screen(then, p, i), p["pause"] == "on" and m.index_below(p["pause_len"], i), []
    ready = [(r, s) for r, s in enumerate(scan["order"], 1) if m.symbols[s] not in held and m.member[end, s] and not np.isnan(m.close[end, s])]
    if places > 0 and not paused:
        room = min(total / box["slots"], money / max(min(places, len(ready)), 1))
        for r, s in ready[:places + 10]:
            px = m.last[end, s] / m.factor[end, s]
            each = px * (1 + slip) * (1 + charge(c, 1.0, "buy"))
            n = max(int(room / each), 0)
            buys.append({"rank": r, "s": m.symbols[s], "price": n2(px), "shares": n, "cost": n2(n * each), "ret": n2(scan["ret"][s] * 100, 1), "rsi": n2(scan["rsi"][s], 1),
                         "mom": momentum(cfg, p, float(scan["ret"][s]), float(scan["rsi"][s]), [float(x[s]) for x in scan["steps"]])["score"]})
    month = m.dates[i].to_period("M") + 1
    return {"date": str(m.dates[i].date()), "due": due, "month": str(month.start_time.date()), "next": str(((month + 1) if due else month).start_time.date()), "sell": [line(s) for s in sell],
            "wait": [line(s) for s in wait], "done": gone, "late": sorted(s for s in held if due and s not in at), "places": max(places, 0), "paused": paused, "buy": buys, "money": n2(money)}


def months(g, box: dict, groups: dict) -> list[dict]:
    """Profit month by month, and the NIFTY 500 over the same days."""
    m = g.market
    if not box["trades"]:
        return []
    first = m.dates.searchsorted(pd.Timestamp(min(t["date"] for t in box["trades"])))
    if first >= len(m.dates):
        return []
    month, out = m.dates.to_period("M").asi8, []
    ends = [i for i in range(first, len(m.dates)) if i == len(m.dates) - 1 or month[i + 1] != month[i]]
    col, splits, index = {s: j for j, s in enumerate(m.symbols)}, {s: actions(g, s)[0] for s in groups}, m.bench.get("NIFTY 500")
    before, a = 0.0, max(first - 1, 0)
    for i in ends:
        now = value = 0.0
        for s, trades in groups.items():
            h = replay(trades, splits[s], str(m.dates[i].date()))
            worth = h["qty"] * m.last[i, col[s]] / m.factor[i, col[s]] if s in col and h["qty"] else h["cost"]
            value, now = value + worth, now + h["taken"] + worth - h["cost"]
        out.append({"to": str(m.dates[i].date()), "stocks": n2(value), "profit": n2(now - before), "ret": n2((now - before) / (box["money"] + before) * 100) if box["money"] + before > 0 else None,
                    "all": n2(now), "index": None if index is None else n2((index[i] / index[a] - 1) * 100)})
        before, a = now, i
    return out[::-1]


def answer(g, ask: dict, p: dict, cfg: dict, today: date | None = None) -> dict:
    """One change or none, then every portfolio in short and the chosen one in full."""
    today = today or date.today()
    chosen = change(g, ask, today)
    items = read(g.folder)
    full = [view(g, x, p, cfg, today) for x in items]
    shown = next((x for x in full if x["id"] == chosen), full[-1] if full else None)
    return {"list": [{**{k: x[k] for k in ("id", "name", "total", "profit", "money")}, "stocks": len(x["rows"]), "sell": len(x["plan"]["sell"]) if x["plan"]["due"] else 0} for x in full],
            "view": shown, "symbols": g.market.symbols, "today": str(today), "day": str(today - timedelta(days=max(today.weekday() - 4, 0))), "file": str(Path(g.folder) / FILE)}
