"""Backtest from the command line, with the checks that a single result needs.

    python -m strategy_lab.momentum500.run [name=value ...]     e.g. rsi_min=60 from=2023-01-01

Prints the result, the same test with nearby settings, and the same portfolio filled by random picks. Saves <main checkout>/reports/momentum500/:
a page that opens without the server, and the trade list (CSV).
"""
import sys
import time

import numpy as np

from strategy_lab.momentum500 import check_params, load_config
from strategy_lab.momentum500.data import load
from strategy_lab.momentum500.engine import deepest_fall, growth, simulate, summary
from strategy_lab.momentum500.report import boot, csv_text, page, run_payload, stock_payload
from strategy_lab.quantman.data import reports_dir

NEARBY = [{"rsi_min": 55}, {"rsi_min": 60}, {"rsi_min": 70}, {"rsi_exit": 50}, {"rsi_exit": 65}, {"ma_len": None}, {"ma_len": 20}, {"ma_len": 100}, {"ma_len": 200},
          {"max_exits": 1}, {"max_exits": 4}, {"max_exits": 12}, {"slots": 8}, {"slots": 20}, {"rank": "rsi"}, {"last_week": "yes"}, {"first_up": "new"}, {"first_up": "none"}, {"stop_pct": 15},
          {"left_index": "sell"}, {"add": "up"}, {"add": "down"}, {"add": "both"}, {"pause": "on"}, {"slippage_pct": 0}, {"slippage_pct": 0.5}]


def line(name: str, s: dict) -> str:
    t, me, h = s["trades"], s["strategy"], [x["strategy"]["cagr"] for x in s["halves"]]
    won = t["won"] / t["closed"] if t["closed"] else float("nan")
    return f"{name:<24}{me['cagr']:>8.1%}{me['fall']:>9.1%}{h[0]:>9.1%}{h[1]:>9.1%}{won:>8.1%}{t['closed']:>8}{t['invested']:>9.0%}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    given = {k: None if v in ("", "null") else v for k, v in (a.split("=", 1) for a in sys.argv[1:])}
    p, bad = check_params(cfg, given)
    if bad:
        sys.exit("; ".join(f"{k}: {v}" for k, v in bad.items()))
    g = load(cfg)
    m, c = g.market, cfg["charges"]
    run = run_payload(m, p, c, g.notes)
    s = run["summary"]
    print(f"{run['dates'][0]} to {run['dates'][-1]}")
    for name in run["lines"]:
        x = s[name]
        print(f"  {name:<10} {x['cagr']:+.1%} a year, total {x['total']:+.1%}, largest fall {x['fall']:.1%} ({x['fall_from']} to {x['fall_to']}), volatility {x['vol']:.1%}")
    for y in s["years"]:
        print("  ", y["year"], "  ".join(f"{k} {v:+.1%}" for k, v in y.items() if k != "year"))
    for h in s["halves"]:
        print("  ", h["from"], "to", h["to"], "  ".join(f"{k} {h[k]['cagr']:+.1%} a year, fall {h[k]['fall']:.1%};" for k in run["lines"]))
    print("  trades:", {k: round(v, 3) if isinstance(v, float) else v for k, v in s["trades"].items()})
    done = sorted((t for t in run["trades"]), key=lambda t: t["net"])
    show = lambda ts: ", ".join(f"{t['s']} {t['in'][:7]} {t['net']:+,.0f} ({t['net'] / t['spent']:+.0%}{', held' if t['why'] == 'OPEN' else ''})" for t in ts)
    print("  worst:", show(done[:6]), "\n  best:", show(done[::-1][:8]))
    print("  ended by:", {k: sum(t["why"] == k for t in run["trades"]) for k in run["reasons"]})
    print("  rebalances:", len(run["log"]), "| stocks passing both filters, median:", int(np.median([e["passed"] for e in run["log"]])),
          "| months with sells left waiting:", sum(bool(e["wait"]) for e in run["log"]), "| months with buying paused:", sum(e["paused"] for e in run["log"]), "| fewest held:", min(e["held"] for e in run["log"]))

    print(f"\n{'Nearby settings':<24}{'a year':>8}{'fall':>9}{'1st half':>9}{'2nd half':>9}{'won':>8}{'closed':>8}{'invested':>9}")
    print(line("your rules", s))
    for change in NEARBY:
        q = {**p, **change}
        print(line(", ".join(f"{k}={v}" for k, v in change.items()), summary(m, simulate(m, q, c), q)), flush=True)

    t0, dips = time.time(), []
    days = (m.dates[m.dates.searchsorted(np.datetime64(p["to"]), side="right") - 1] - m.dates[m.dates.searchsorted(np.datetime64(p["from"])) - 1]).days
    while len(dips) < 200 and time.time() - t0 < 60:
        v = np.append(p["capital"], simulate(m, {**p, "lucky_dip": len(dips)}, c)["value"])
        dips.append((growth(v, days), deepest_fall(v)[0]))
    got = np.array(dips)
    print(f"\nRandom picks from the index, same portfolio and exit rules, {len(got)} tries: a year {np.percentile(got[:, 0], 5):.1%} / {np.median(got[:, 0]):.1%} / "
          f"{np.percentile(got[:, 0], 95):.1%} (5th, middle, 95th); your rules beat {np.mean(got[:, 0] < s['strategy']['cagr']):.0%} of them")

    out = reports_dir({"data": {"reports_dir": None}}) / "momentum500"
    out.mkdir(parents=True, exist_ok=True)
    name, text = f"momentum500_{p['from']}_to_{p['to']}", csv_text(run)
    stocks = {t["n"]: stock_payload(m, p, t["s"], t["in"], t["out"]) for t in run["trades"]}
    (out / f"{name}.html").write_text(page(boot(cfg, m, g.first, g.folder, run=run, stocks=stocks, csv=text)), encoding="utf-8")
    (out / f"{name}_trades.csv").write_text(text, encoding="utf-8-sig", newline="")
    print(out / f"{name}.html")


if __name__ == "__main__":
    main()
