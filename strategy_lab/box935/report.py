"""Everything the page shows: results of a run, each exit condition in words, chart data per day, and the saved copy.

    python -m strategy_lab.box935.report [name=value ...]      e.g. from=2024-01-01 wait_min=45 fallback_pct=null

writes <main checkout>/reports/box935/: a page that opens without the server (one run, parameters fixed) and the trade list (CSV).
The page with changeable parameters is served by serve.py; both use page.html.
"""
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

from strategy_lab.box935 import load_config
from strategy_lab.box935.data import CLOSE, MINUTES, POINT, Market, load
from strategy_lab.box935.engine import clock, ema_then_now, rsi_live, rsi_readings, simulate
from strategy_lab.quantman import data as D

PAGE = Path(__file__).with_name("page.html")
GUIDE = Path(__file__).with_name("guide.html")
REASONS = {"LOSS": "In loss at the first check", "SMALL": "Profit too small at the first check", "FALLBACK": "Profit fell back",
           "RSI": "RSI turned back", "TIME": "End of the day", "SL": "Stop-loss", "TP": "Target", "EARLY": "Target during the hold", "DATA_END": "Prices ended"}


# ---------------------------------------------------------------- words
def px(x: float) -> str:
    return f"{x / POINT:,.2f}"


def gain(x: float, buy: float) -> str:
    return f"{(x - buy) / buy * 100:+.1f}%".replace("-", "\u2212")


def signed(v: float) -> str:
    return f"{v:+g}%".replace("-", "\u2212")


def rsi_text(v: float, edge: float) -> str:
    """RSI to one decimal, or as many as it takes not to look equal to the level it just missed or crossed (64.96, not 65.0)."""
    return next((s for n in range(1, 6) if float(s := f"{v:.{n}f}") != edge or v == edge), f"{v}")


def reason(t: dict) -> str:
    return ("LOSS" if t["px_chk"] <= t["buy"] else "SMALL") if t["why"] == "CHECK" else t["why"]


def rules(p: dict) -> dict:
    """The condition behind each exit reason, in words, for these parameters."""
    live = p["rsi_check"] == "live"
    wait = f"{p['wait_min']} min" + (f" ({p['late_wait_min']} min if bought from {p['late_from']})" if p["late_from"] <= p["last_entry"] else "")
    out = {"LOSS": f"After {wait} the option was at or below the buy price (it had to be above {signed(p['check_pct'])})",
           "SMALL": f"After {wait} the option was in profit, but not above {signed(p['check_pct'])}",
           "RSI": f"CE: a {p['rsi_tf']}-min candle closed with RSI at {p['ce_arm']:g} or more, then RSI {'fell' if live else 'closed'} below {p['ce_exit']:g}. "
                  f"PE: RSI closed at {p['pe_arm']:g} or less, then {'rose' if live else 'closed'} above {p['pe_exit']:g}"
                  + (". RSI is checked every minute" if live else ""),
           "TIME": f"No other exit came before {p['square_off']}",
           "DATA_END": "No option price was available later in the day"}
    if p["fallback_pct"] is not None:
        out["FALLBACK"] = f"After passing the check, the option came back down to the buy price {signed(p['fallback_pct'])}"
    if p["sl_pct"] is not None:
        out["SL"] = f"The option fell {p['sl_pct']:g}% below the buy price"
    if p["tp_pct"] is not None:
        out["TP"] = f"The option rose {p['tp_pct']:g}% above the buy price"
    if p["hold_tp_pct"] is not None:
        out["EARLY"] = f"The option rose {p['hold_tp_pct']:g}% above the buy price in the first {wait}"
    return out


def condition(t: dict, p: dict) -> str:
    """One or two sentences: the exact values that closed this trade."""
    buy, out, up = t["buy"], clock(t["t_out"]), t["side"] == "CE"
    tf, live, arm = p["rsi_tf"], p["rsi_check"] == "live", p["ce_arm"] if up else p["pe_arm"]
    ends = ("below", p["ce_exit"]) if up else ("above", p["pe_exit"])
    if t["why"] == "CHECK":
        return (f"At {out}, {t['t_out'] - t['t_in']} min after buying, the option was at {px(t['px_chk'])}, {gain(t['px_chk'], buy)} on the buy price "
                f"of {px(buy)}. It had to be above {px(t['need'])} ({signed(p['check_pct'])}) to stay in.")
    if t["why"] == "FALLBACK":
        peak = f" and went as high as {px(t['hi'])} ({gain(t['hi'], buy)}) at {clock(t['hi_t'])}" if t["hi_t"] > t["t_chk"] else ""
        fell = f"came back down to {px(t['back'])}" if t["raw_out"] == t["back"] else f"opened at {px(t['raw_out'])}, under {px(t['back'])}"
        return (f"It passed the {clock(t['t_chk'])} check at {px(t['px_chk'])} ({gain(t['px_chk'], buy)}){peak}. "
                f"At {out} it {fell}, the exit line at {signed(p['fallback_pct'])}.")
    if t["why"] == "RSI":
        far = f", went to {t['ext_v']:.1f} by {clock(t['ext_t'])}" if t["ext_t"] != t["arm_t"] else ""
        if t["t_out"] == t["t_chk"]:
            return (f"{tf}-min RSI closed at {t['arm_v']:.1f} at {clock(t['arm_t'])}, but when the {t['wait']}-min hold ended at {out} it was "
                    f"already back {ends[0]} {ends[1]:g}, at {rsi_text(t['rsi_out'], ends[1])}.")
        how = ("fell to" if up else "rose to") if live else "closed at"
        return (f"{tf}-min RSI closed at {t['arm_v']:.1f} at {clock(t['arm_t'])}{far}, and {how} {rsi_text(t['rsi_out'], ends[1])} at {out}, "
                f"back {ends[0]} {ends[1]:g}.")
    if t["why"] == "TIME":
        if t["t_chk"] is None:
            return f"The {t['wait']}-min hold was not over by {p['square_off']}, so it closed at the day's exit time."
        if t["arm_t"] is not None:
            turn = ("fall" if up else "rise") if live else "close"
            what = f"RSI got to {t['arm_v']:.1f} at {clock(t['arm_t'])} and did not {turn} back {ends[0]} {ends[1]:g} before that"
        elif t["ext_v"] is not None:
            what = f"no {tf}-min candle closed with RSI at {arm:g} or {'more' if up else 'less'} (the {'highest' if up else 'lowest'} was {rsi_text(t['ext_v'], arm)})"
        else:
            what = "there was no RSI reading"
        kept = "" if p["fallback_pct"] is None else f", and the profit never fell back to {signed(p['fallback_pct'])}"
        return f"It was still open at {p['square_off']}: {what}{kept}."
    if t["why"] == "SL":
        return f"At {out} the option fell to {px(t['raw_out'])}, the {p['sl_pct']:g}% stop-loss on the buy price of {px(buy)}."
    if t["why"] == "TP":
        return f"At {out} the option reached {px(t['raw_out'])}, the {p['tp_pct']:g}% target on the buy price of {px(buy)}."
    if t["why"] == "EARLY":
        return (f"At {out}, {t['t_out'] - t['t_in']} min after buying, the option reached {px(t['raw_out'])}, the {p['hold_tp_pct']:g}% target on the buy price "
                f"of {px(buy)}. This target counts only in the first {t['wait']} min.")
    return f"The last option price of the day was at {out}."


def steps(t: dict, p: dict) -> list[list[str]]:
    """Every exit rule in the order it applies: [rule, what happened, state]; state = exit (closed the trade) | ok | no | skip."""
    buy, why, up, rows = t["buy"], t["why"], t["side"] == "CE", []
    after = t["t_chk"] is not None and why != "CHECK"          # the trade lived past the first check
    gone = "Already closed"
    for key, name, sign, edge, word in (("sl", "Stop-loss", -1, "lo", "Lowest"), ("tp", "Target", 1, "hi", "Highest")):
        if t[key] is not None:
            hit = why == key.upper()
            rows.append([f"{name} at {px(t[key])} ({signed(sign * p[key + '_pct'])})",
                         f"{clock(t['t_out'])} at {px(t['raw_out'])}" if hit else f"{word} price {px(t[edge])} at {clock(t[edge + '_t'])}",
                         "exit" if hit else "no"])
    if t["early"] is not None:
        rows.append([f"Target in the first {t['wait']} min at {px(t['early'])} ({signed(p['hold_tp_pct'])})",
                     f"{clock(t['t_out'])} at {px(t['raw_out'])}" if why == "EARLY" else "Did not happen", "exit" if why == "EARLY" else "no"])
    rows.append([f"Hold {t['wait']} min without any exit", f"{clock(t['t_in'])} to {clock(t['t_in'] + t['wait'])}" if t["t_chk"] is not None
                 else gone, "ok" if t["t_chk"] is not None else "skip"])
    rows.append([f"Then profit must be above {signed(p['check_pct'])} (option above {px(t['need'])})",
                 f"{clock(t['t_chk'])} at {px(t['px_chk'])} ({gain(t['px_chk'], buy)})" if t["t_chk"] is not None else gone,
                 "exit" if why == "CHECK" else "ok" if after else "skip"])
    arm, leave = (p["ce_arm"], p["ce_exit"]) if up else (p["pe_arm"], p["pe_exit"])
    armed = after and t["arm_t"] is not None
    far = "no reading" if t["ext_v"] is None else f"{'Highest' if up else 'Lowest'} {rsi_text(t['ext_v'], arm)} at {clock(t['ext_t'])}"
    live = p["rsi_check"] == "live"
    rows.append([f"{p['rsi_tf']}-min candle closes with RSI at {arm:g} or {'more' if up else 'less'}",
                 f"{t['arm_v']:.1f} at {clock(t['arm_t'])}" if armed else far if after else gone, "ok" if armed else "no" if after else "skip"])
    rows.append([f"After that, RSI {('falls' if up else 'rises') if live else 'closes'} {'below' if up else 'above'} {leave:g}"
                 + (" (checked every minute)" if live else ""),
                 f"{rsi_text(t['rsi_out'], leave)} at {clock(t['t_out'])}" if why == "RSI" else "Did not happen" if after else gone,
                 "exit" if why == "RSI" else "no" if after else "skip"])
    if p["fallback_pct"] is not None:
        rows.append([f"Profit falls back to {signed(p['fallback_pct'])} (option at {px(t['back'])})",
                     f"{clock(t['t_out'])} at {px(t['raw_out'])}" if why == "FALLBACK" else "Did not happen" if after else gone,
                     "exit" if why == "FALLBACK" else "no" if after else "skip"])
    rows.append([f"Close everything at {p['square_off']}", f"{clock(t['t_out'])} at {px(t['raw_out'])}" if why == "TIME" else gone,
                 "exit" if why == "TIME" else "skip"])
    return rows


# ---------------------------------------------------------------- data for the page
SEND = ("n", "d", "k", "side", "strike", "expiry", "t_sig", "sig_close", "box_hi", "box_lo", "away", "into", "ema", "t_in", "raw_in", "buy", "wait", "t_chk", "px_chk",
        "need", "back", "sl", "tp", "early", "t_out", "raw_out", "hi", "hi_t", "lo", "lo_t", "est", "stale", "gross", "costs", "net")


def run_payload(m: Market, p: dict) -> dict:
    res = simulate(m, p)
    trades = [{**{k: t[k] for k in SEND}, "why": reason(t), "cond": condition(t, p), "rsi_chk": t["rsi_chk"] and round(t["rsi_chk"], 2)}
              for t in res["trades"]]
    quiet: dict[str, int] = {}
    for d in res["days"]:
        if not d["n"]:
            quiet[d["note"]] = quiet.get(d["note"], 0) + 1
    return {"params": p, "rules": rules(p), "reasons": REASONS, "trades": trades, "sessions": [d["d"] for d in res["days"]], "quiet": quiet,
            "skips": {d["d"]: d["skip"] for d in res["days"] if d["skip"]},
            "left_out": [[d, why] for d, why in m.left_out.items() if p["from"] <= d <= p["to"]]}


def candles(a: np.ndarray, tf: int) -> list[list[int]]:
    """1-min rows -> [start minute, open, high, low, close] per tf minutes, skipping minutes without a price."""
    out = []
    for s in range(0, len(a), tf):
        x = a[s:s + tf]
        x = x[x[:, CLOSE] > 0]
        if len(x):
            out.append([s, int(x[0, 0]), int(x[:, 1].max()), int(x[:, 2].min()), int(x[-1, CLOSE])])
    return out


def day_payload(m: Market, p: dict, d: str) -> dict:
    """Charts and exit checks of one session: NIFTY and option candles, RSI at candle closes (and by minute, if it is checked live), what each
    rule did. dots = the RSI values that counted, [minute, value, text]: where it reached the level, then where it sold."""
    i, tf, key = m.dates.index(d), p["signal_tf"], (p["rsi_tf"], p["rsi_len"])
    live = rsi_live(m, *key)[d] if p["rsi_check"] == "live" else None
    opts, _ = m.options(i)
    rsi = [[t, round(v, 2)] for t, v in rsi_readings(m, *key)[d] if v is not None]
    trades = {}
    for t in simulate(m, {**p, "from": d, "to": d})["trades"]:
        a = opts[(t["side"], t["strike"])]
        dots = [[t["arm_t"], round(t["arm_v"], 2), f"{t['arm_v']:.1f}"]] if t["arm_t"] is not None and t["why"] != "CHECK" else []
        price, rows = {x: int(a[x - 1, CLOSE]) or None for x in range(1, MINUTES + 1)}, {x: v for x, v in rsi if x > 0}
        if t["why"] == "RSI":
            out, v = t["t_out"], t["rsi_out"]
            dots.append([out, round(v, 2), rsi_text(v, p["ce_exit"] if t["side"] == "CE" else p["pe_exit"])])
            price[out], rows[out] = t["raw_out"], round(v, 2)
        table = [[x, rows[x], int(m.spot[i][x - 1, CLOSE]), price[x]] for x in sorted(rows)]
        trades[t["k"]] = {"steps": steps(t, p), "bars": candles(a, tf), "table": table, "dots": dots}
    return {"tf": tf, "spot": candles(m.spot[i], tf), "rsi": rsi, "live": live and [v and round(v, 2) for v in live], "trades": trades,
            "ema": [] if p["trend"] == "off" else [[t, round(v / 100, 2)] for t, (_, v) in ema_then_now(m, tf, p["trend_ema"], p["trend_back"])[d].items()]}


def page(boot: dict) -> str:
    data = json.dumps(boot, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    return PAGE.read_text(encoding="utf-8").replace("/*BOOT*/null", data)


def boot(cfg: dict, m: Market, **more) -> dict:
    return {"fields": cfg["fields"], "defaults": load_config()["params"], "first": m.dates[0], "last": m.dates[-1],
            "folder": str(D.raw_dir(cfg)), **more}


# ---------------------------------------------------------------- saved copy
def csv_text(run: dict) -> str:
    money = lambda x: round(x, 2)
    rows = [{"Trade": t["n"], "Date": t["d"], "Trade of day": t["k"], "Option": f"{t['strike']} {t['side']}", "Expiry": t["expiry"],
             "Box high": t["box_hi"] / POINT, "Box low": t["box_lo"] / POINT, "Breakout candle closed": clock(t["t_sig"]),
             "NIFTY close": t["sig_close"] / POINT, "Buy time": clock(t["t_in"]), "Buy price": t["raw_in"] / POINT,
             "Sell time": clock(t["t_out"]), "Sell price": t["raw_out"] / POINT, "Minutes held": t["t_out"] - t["t_in"],
             "Exit reason": REASONS[t["why"]], "Exit condition": t["cond"], "Gross Rs": money(t["gross"]), "Costs Rs": money(t["costs"]),
             "Net Rs": money(t["net"])} for t in run["trades"]]
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, rows[0].keys() if rows else ["Trade"])
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(sys.argv[1:])
    m, p = load(cfg), cfg["params"]
    run = run_payload(m, p)
    if not run["trades"]:
        sys.exit("No trades with these parameters.")
    out = D.reports_dir(cfg) / "box935"
    out.mkdir(parents=True, exist_ok=True)
    name = f"box935_{p['from']}_to_{p['to']}"
    days = {d: day_payload(m, p, d) for d in sorted({t["d"] for t in run["trades"]})}
    text = csv_text(run)
    (out / f"{name}.html").write_text(page(boot(cfg, m, run=run, days=days, csv=text)), encoding="utf-8")
    (out / "user_guide.html").write_text(GUIDE.read_text(encoding="utf-8"), encoding="utf-8")       # the saved page links to it
    (out / f"{name}_trades.csv").write_text(text, encoding="utf-8-sig", newline="")
    net = [t["net"] for t in run["trades"]]
    print(f"{p['from']} to {p['to']}: {len(net)} trades in {len(run['sessions'])} sessions, {sum(x > 0 for x in net)} won, net Rs {sum(net):,.0f}")
    print(out / f"{name}.html", f"({(out / f'{name}.html').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
