"""How did stocks do after the exit rule sold them? Run: python -m strategy_lab.momentum500.after_exit [--csv file]

Each stock is followed from the open it was sold at, whether or not the strategy bought it again later. A horizon counts only when it has fully passed.
A stock that stopped trading keeps its last price. Compared with the NIFTY 500 index, the average NIFTY 500 stock of that day, and the stock bought in its place
(sales and buys of one rebalance are paired in order: weakest sold, best ranked bought).
"""
import argparse

import numpy as np
import pandas as pd

from strategy_lab.momentum500 import check_params, defaults, load_config
from strategy_lab.momentum500.data import load
from strategy_lab.momentum500.engine import Market, simulate

MONTHS = (1, 3, 6, 12)
PERIODS = (("2016-01-01", "2021-12-31"), ("2022-01-01", "2026-12-31"))


def exits(m: Market, r: dict) -> pd.DataFrame:
    """One row per rule exit; returns are fractions, NaN where the horizon has not passed or nothing was bought instead."""
    end, rows = len(m.dates) - 1, []
    gone = np.array([np.flatnonzero(~np.isnan(m.close[:, j]))[-1] if (~np.isnan(m.close[:, j])).any() else -1 for j in range(len(m.symbols))])
    swap = {(e["i"], s): b for e in r["log"] for s, b in zip(sorted(e["sold"], key=lambda s: e["weak"].index(s) if s in e["weak"] else 99), e["bought"])}
    for t in r["trades"]:
        if t["why"] != "RULE":
            continue
        i, s = t["i_out"], t["s"]
        to = swap.get((i, s))
        row = {"stock": m.symbols[s], "bought": m.dates[t["i_in"]], "sold": m.dates[i], "trade": t["net"] / t["spent"], "instead": m.symbols[to] if to is not None else None,
               "again": any(x["s"] == s and x["i_in"] >= i for x in r["trades"]), "stopped": gone[s] < end}
        for n in (*MONTHS, 0):
            day = m.dates[i] + pd.DateOffset(months=n)
            if n and day > m.dates[-1]:
                k = None
            else:
                k = m.dates.searchsorted(day, side="right") - 1 if n else end
            at = f"{n}m" if n else "now"
            row[at] = row[f"{at}_index"] = row[f"{at}_average"] = row[f"{at}_instead"] = np.nan
            if k is not None and k > i:
                members = np.flatnonzero(m.member[i] & ~np.isnan(m.open[i]))
                row[at], row[f"{at}_index"] = m.last[k, s] / m.open[i, s] - 1, m.bench["NIFTY 500"][k] / m.bench["NIFTY 500"][i - 1] - 1
                row[f"{at}_average"] = float(np.mean(m.last[k, members] / m.open[i, members] - 1))
                if to is not None:
                    row[f"{at}_instead"] = m.last[k, to] / m.open[i, to] - 1
        rows.append(row)
    return pd.DataFrame(rows)


def spread(gap: pd.Series, when: pd.Series, draws: int = 4000) -> tuple[float, float]:
    """95% range of the average, redrawing whole quarters because sales close together share their luck."""
    if gap.empty:
        return np.nan, np.nan
    groups = [g.to_numpy() for _, g in gap.groupby(when.dt.to_period("Q"))]
    sums, n, rng = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups]), np.random.default_rng(1)
    pick = rng.integers(0, len(groups), (draws, len(groups)))
    return tuple(np.percentile(sums[pick].sum(1) / n[pick].sum(1), [2.5, 97.5]))


def table(x: pd.DataFrame) -> pd.DataFrame:
    out = []
    for at in [f"{n}m" for n in MONTHS]:
        d = x[x[at].notna()]
        if d.empty:
            continue
        both = d[d[f"{at}_instead"].notna()]
        gap = d[at] - d[f"{at}_average"]
        low = spread(gap, d["sold"])
        out.append({"after": at, "sales": len(d), "average": d[at].mean(), "middle": d[at].median(), "rose": (d[at] > 0).mean(), "index": d[f"{at}_index"].mean(), "avg stock": d[f"{at}_average"].mean(),
                    "beat index": (d[at] > d[f"{at}_index"]).mean(), "gap to avg stock": gap.mean(), "gap low": low[0], "gap high": low[1],
                    "pairs": len(both), "sold (pairs)": both[at].mean(), "replacement": both[f"{at}_instead"].mean(), "replacement better": (both[f"{at}_instead"] > both[at]).mean(),
                    "swap low": (w := spread(both[f"{at}_instead"] - both[at], both["sold"]))[0], "swap high": w[1]})
    return pd.DataFrame(out).set_index("after")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--csv")
    a = a.parse_args()
    cfg = load_config()
    m, kept = load(cfg).market, []
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for start, end in PERIODS:
        p, bad = check_params(cfg, {**defaults(cfg), "from": start, "to": end})
        assert not bad, bad
        x = exits(m, simulate(m, p, cfg["charges"]))
        kept.append(x.assign(period=start[:4]))
        print(f"\n{start} to {end}: {len(x)} rule exits, {int(x['again'].sum())} bought again later, {int(x['stopped'].sum())} no longer trade, {int(x['instead'].isna().sum())} with no replacement that day")
        print(table(x).T.round(3).to_string())
        now = x[x["now"].notna()]
        print(f"To the newest close: average {now['now'].mean():+.1%}, middle {now['now'].median():+.1%}, index average {now['now_index'].mean():+.1%}, {(now['now'] > now['now_index']).mean():.0%} beat the index")
        full = x[x["12m"].notna()].sort_values("12m")
        show = ["stock", "bought", "sold", "trade", "12m", "12m_index", "now", "instead", "12m_instead", "again", "stopped"]
        print("Largest falls in the 12 months after:\n", full[show].head(8).round(3).to_string(index=False))
        print("Largest rises in the 12 months after:\n", full[show].tail(8)[::-1].round(3).to_string(index=False))
        for name, part in (("sold at a profit", x[x["trade"] > 0]), ("sold at a loss", x[x["trade"] <= 0])):
            d = part[part["6m"].notna()]
            print(f"{name}: {len(d)} sales, 6 months later average {d['6m'].mean():+.1%}, middle {d['6m'].median():+.1%}, against the average stock {(d['6m'] - d['6m_average']).mean():+.1%}")
    if a.csv:
        pd.concat(kept).round(4).to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
