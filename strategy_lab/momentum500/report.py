"""Everything the page shows, built from one run."""
import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_lab.momentum500 import defaults, load_config
from strategy_lab.momentum500.engine import Market, charge, screen, simulate, summary
from strategy_lab.momentum500.scores import momentum

PAGE = Path(__file__).with_name("page.html").read_text(encoding="utf-8")     # read once, so a running server never mixes versions
REASONS = {"RULE": "Exit rule", "STOP": "Stop-loss", "LEFT": "Left NIFTY 500", "GONE": "Stopped trading", "OPEN": "Still held"}


def day(m: Market, i: int | None) -> str | None:
    return None if i is None else str(m.dates[i].date())


def num(x, digits: int = 2):
    return None if x is None or not np.isfinite(x) else round(float(x), digits)


def why(t: dict, p: dict) -> str:
    """The exact values that closed this trade."""
    if t["why"] == "RULE":
        ma = f" and the close was {t['close_out']:,.2f}, below its {p['ma_len']}-day average of {t['ma_out']:,.2f}" if t["ma_out"] is not None else ""
        return f"Weekly RSI was {t['rsi_out']:.1f}, below {p['rsi_exit']:g}{ma}."
    return {"STOP": f"The close was {p['stop_pct'] or 0:g}% or more below the average buy price.", "LEFT": "The stock left the NIFTY 500.",
            "GONE": "The stock no longer trades under this listing, so the last price is used.",
            "OPEN": "Valued at the last close of the period."}[t["why"]]


def portfolio(m: Market, p: dict, r: dict, trades: list[dict]) -> dict:
    """What is held at the last close of the period, biggest first, and where each stock stands on the exit rule."""
    end, total = r["hi"] - 1, r["value"][-1]
    rsi, ma = m.rsi_at(p["rsi_len"], end), m.average(p["ma_len"])[end] if p["ma_len"] else None
    rows = []
    for t, shown in trades:
        if t["why"] == "OPEN":
            s, worth = t["s"], t["spent"] + t["net"]
            low, under = bool(rsi[s] < p["rsi_exit"]), ma is None or bool(m.last[end, s] < ma[s])
            rows.append({"n": shown["n"], "shares": num(t["qty"] * m.factor[end, s], 0), "buy": num(t["buy"] / m.factor[end, s]),
                         "price": num(m.last[end, s] / m.factor[end, s]), "value": num(worth),
                         "part": num(worth / total * 100, 1), "rsi": num(rsi[s], 1), "ma": None if ma is None else num(ma[s] / m.factor[end, s]), "low": low, "under": under})
    return {"date": day(m, end), "rows": sorted(rows, key=lambda x: -x["value"]), "cash": num(total - r["invested"][-1]), "total": num(total)}


def fresh_start(m: Market, p: dict, charges: dict, cfg: dict, spare: int = 10) -> dict:
    """What the rules would buy from cash at the next open, judged on the newest close in the data, whatever the test period. Sizes use that close."""
    i = len(m.dates) - 1
    scan, c, slip = screen(m, p, i), charges if p["charges"] == "on" else None, p["slippage_pct"] / 100
    ma = m.average(p["ma_len"])[i] if p["ma_len"] else None
    share = p["capital"] / p["slots"] * (p["first_pct"] / 100 if p["add"] != "off" else 1)
    cash, picked, rows, order = float(p["capital"]), 0, [], scan["order"]
    for k, s in enumerate(order):
        free = p["slots"] - picked
        if free <= 0 and len([x for x in rows if x["state"] == "next"]) >= spare:
            break
        price = m.last[i, s] / m.factor[i, s]
        each = price * (1 + slip) * (1 + charge(c, 1.0, "buy"))
        n = int(min(share, cash / min(free, len(order) - k)) / each) if free > 0 else 0
        state = "next" if free <= 0 else "buy" if n else "costly"
        if n:
            picked, cash = picked + 1, cash - n * each
        rows.append({"rank": k + 1, "s": m.symbols[s], "price": num(price), "ret": num(scan["ret"][s] * 100, 1), "steps": [num(x[s] * 100, 1) for x in scan["steps"]],
                     "rsi": num(scan["rsi"][s], 1), "ma": None if ma is None else num((m.last[i, s] / ma[s] - 1) * 100, 1), "day": num((m.last[i, s] / m.last[i - 1, s] - 1) * 100, 1),
                     "state": state, "shares": n, "cost": num(n * each),
                     "mom": momentum(cfg, p, float(scan["ret"][s]), float(scan["rsi"][s]), [float(x[s]) for x in scan["steps"]])})
    w = np.searchsorted(m.week_ends, i, side="right") - 1
    return {"date": day(m, i), "week": day(m, m.week_ends[w]) if w >= 0 else None, "index": scan["in_index"], "strong": scan["strong"], "passed": len(order),
            "rows": rows, "cash": num(cash), "paused": p["pause"] == "on" and m.index_below(p["pause_len"], i)}


def run_payload(m: Market, p: dict, charges: dict, notes: dict | None = None, cfg: dict | None = None) -> dict:
    r = simulate(m, p, charges)
    lo, hi = r["lo"], r["hi"]
    lines = {"strategy": r["value"]}
    for name, b in m.bench.items():
        lines[name] = b[lo:hi] / b[max(lo - 1, 0)] * p["capital"]
    trades, listed = [], sorted(r["trades"], key=lambda t: (t["i_in"], t["rank"]))
    for n, t in enumerate(listed, 1):
        trades.append({"n": n, "s": m.symbols[t["s"]], "in": day(m, t["i_in"]), "out": day(m, t["i_out"]), "buy": num(t["buy"]), "sell": num(t["out"]),
                       "shares": t["shares"], "paid": num(t["paid"]), "spent": num(t["spent"]), "net": num(t["net"]), "why": t["why"], "text": why(t, p),
                       "buys": [[day(m, b["i"]), b["shares"], num(b["paid"]), num(b["spent"])] for b in t["buys"]],
                       "rank": t["rank"], "rsi": num(t["rsi_in"], 1), "ret": num(t["ret_in"] * 100, 1), "steps": [num(x * 100, 1) for x in t["steps_in"]]})
    name = lambda ids: [m.symbols[s] for s in ids]
    log = [{"d": day(m, e["i"]), "in": name(e["bought"]), "more": name(e["added"]), "out": name(e["sold"]), "wait": name(e["waiting"]), "strong": e["strong"], "passed": e["passed"],
            "index": e["in_index"], "held": e["held"], "paused": e["paused"]} for e in r["log"]]
    return {"params": p, "summary": summary(m, r, p), "dates": [str(d.date()) for d in m.dates[lo:hi]], "lines": {k: np.round(v, 0).tolist() for k, v in lines.items()},
            "invested": np.round(r["invested"] / r["value"] * 100, 1).tolist(), "trades": trades, "portfolio": portfolio(m, p, r, list(zip(listed, trades))), "fresh": fresh_start(m, p, charges, cfg or load_config()), "log": log, "reasons": REASONS, "notes": notes or {}}


def stock_payload(m: Market, p: dict, symbol: str, start: str, end: str | None) -> dict:
    """Daily closes with the exit average, and weekly RSI, around one trade."""
    s = m.symbols.index(symbol)
    a = m.dates.searchsorted(pd.Timestamp(start) - pd.DateOffset(months=p["far_months"] + 1))
    b = m.dates.searchsorted(pd.Timestamp(end or p["to"]) + pd.DateOffset(months=2), side="right")
    weeks = [w for w, i in enumerate(m.week_ends) if a <= i < b]
    ma = m.average(p["ma_len"])[a:b, s] if p["ma_len"] else []
    return {"dates": [str(d.date()) for d in m.dates[a:b]], "close": [num(x) for x in m.close[a:b, s]], "ma": [num(x) for x in ma],
            "rsi": [[int(m.week_ends[w] - a), num(m.rsi(p["rsi_len"])[w, s], 1)] for w in weeks]}


def csv_text(run: dict) -> str:
    rows = [{"Trade": t["n"], "Stock": t["s"], "Bought": t["in"], "Sold": t["out"] or "", "Average buy price (adjusted)": t["buy"], "Sell price (adjusted)": t["sell"],
             "Shares in first buy": t["shares"], "Price paid in first buy": t["paid"],
             "Extra buys": "; ".join(f"{d}: {n} at {paid}" for d, n, paid, _ in t["buys"][1:]), "Money put in Rs": t["spent"], "Profit after costs Rs": t["net"],
             "Return %": round(t["net"] / t["spent"] * 100, 2), "Reason": REASONS[t["why"]], "Detail": t["text"], "Rank at buy": t["rank"],
             "Weekly RSI at buy": t["rsi"], "Ranking-period return % at buy": t["ret"]} for t in run["trades"]]
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, rows[0].keys() if rows else ["Trade"])
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def boot(cfg: dict, m: Market, first: str, folder: str, **more) -> dict:
    return {"fields": cfg["fields"], "scores": cfg["scores"], "defaults": defaults(cfg), "first": first, "last": day(m, len(m.dates) - 1), "folder": folder, **more}


def page(data: dict) -> str:
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    return PAGE.replace("/*BOOT*/null", text)
