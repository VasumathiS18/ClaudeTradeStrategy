"""One change of the rules against the rules as they are. Run: python -m strategy_lab.momentum500.compare first_up=new [name=value ...]

A small change moves every later trade, so one start date proves little: each period is also run from twelve different start months.
"""
import sys

import numpy as np
import pandas as pd

from strategy_lab.momentum500 import check_params, load_config
from strategy_lab.momentum500.data import load
from strategy_lab.momentum500.engine import Market, simulate, summary

PERIODS = (("2016-01-01", "2021-12-31"), ("2022-01-01", "2026-12-31"), ("2016-01-01", "2026-12-31"))


def monthly(m: Market, r: dict, capital: float) -> pd.Series:
    """Log return of each calendar month."""
    v = pd.Series(r["value"], index=m.dates[r["lo"]:r["hi"]])
    v = v.groupby(v.index.to_period("M")).last()
    return np.log(v / v.shift(1, fill_value=capital))


def luck(gap: np.ndarray, block: int = 6, draws: int = 5000) -> tuple[float, float]:
    """95% range of the yearly gap, redrawing half-years of monthly differences."""
    n, rng = len(gap), np.random.default_rng(1)
    at = rng.integers(0, n, (draws, int(np.ceil(n / block))))
    idx = (at[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
    return tuple(np.expm1(np.percentile(gap[idx].mean(1) * 12, [2.5, 97.5])))


def key(m: Market, t: dict) -> tuple:
    return m.symbols[t["s"]], str(m.dates[t["i_in"]].date())


def trades_text(m: Market, ts: list[dict], most: int = 12) -> str:
    ts = sorted(ts, key=lambda t: -abs(t["net"] / t["spent"]))
    return ", ".join(f"{m.symbols[t['s']]} {m.dates[t['i_in']].date()} {t['net'] / t['spent']:+.0%}{' held' if t['why'] == 'OPEN' else ''}" for t in ts[:most])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg, change = load_config(), {k: v or None for k, v in (a.split("=", 1) for a in sys.argv[1:])}
    m = load(cfg).market
    for start, end in PERIODS:
        out = {}
        for name, extra in (("now", {}), ("changed", change)):
            p, bad = check_params(cfg, {"from": start, "to": end, **extra})
            if bad:
                sys.exit(str(bad))
            r = simulate(m, p, cfg["charges"])
            s = summary(m, r, p)
            out[name] = (p, r, s)
            done = [t["net"] / t["spent"] for t in r["trades"] if t["why"] != "OPEN"]
            seen, again = set(), []
            for t in sorted(r["trades"], key=lambda t: t["i_in"]):
                if t["s"] in seen:
                    again.append(t["net"] / t["spent"])
                seen.add(t["s"])
            print(f"{start[:4]}-{end[:4]} {name:<8} {s['strategy']['cagr']:6.1%} a year, fall {s['strategy']['fall']:6.1%}, end {r['value'][-1]:>12,.0f}, closed {len(done)}, won {np.mean(np.array(done) > 0):.0%}, "
                  f"bought again {len(again)} (won {np.mean(np.array(again) > 0) if again else 0:.0%}, average {np.mean(again) if again else 0:+.1%}, middle {np.median(again) if again else 0:+.1%}), invested {s['trades']['invested']:.0%}")
        gap = (monthly(m, out["changed"][1], p["capital"]) - monthly(m, out["now"][1], p["capital"])).to_numpy()
        lo, hi = luck(gap)
        print(f"  gap {np.expm1(gap.mean() * 12):+.1%} a year, 95% range {lo:+.1%} to {hi:+.1%}")
        sets = {n: {key(m, t): t for t in out[n][1]["trades"]} for n in out}
        print("  only with the change:", len(set(sets["changed"]) - set(sets["now"])), "|", trades_text(m, [t for k, t in sets["changed"].items() if k not in sets["now"]]))
        print("  only as it is now:   ", len(set(sets["now"]) - set(sets["changed"])), "|", trades_text(m, [t for k, t in sets["now"].items() if k not in sets["changed"]]))
        gaps = []
        for k in range(12):
            a = str((pd.Timestamp(start) + pd.DateOffset(months=k)).date())
            two = []
            for extra in ({}, change):
                p, _ = check_params(cfg, {"from": a, "to": end, **extra})
                two.append(summary(m, simulate(m, p, cfg["charges"]), p)["strategy"])
            gaps.append((a[:7], two[0]["cagr"], two[1]["cagr"], two[0]["fall"], two[1]["fall"]))
        d = np.array([x[2] - x[1] for x in gaps])
        print("  start month: now / changed:", "; ".join(f"{a} {x:.1%}/{y:.1%}" for a, x, y, *_ in gaps))
        print(f"  twelve starts: better in {(d > 0).sum()}, worse in {(d < 0).sum()}, average gap {d.mean():+.1%}, largest fall on average {np.mean([x[3] for x in gaps]):.1%} now, {np.mean([x[4] for x in gaps]):.1%} changed\n")


if __name__ == "__main__":
    main()
