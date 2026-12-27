"""Backtest the 101 formulaic alphas as intraday option BUYING on saved option premiums.

    python -m strategy_lab.run_alphas101_options [--raw DIR] [--out DIR] [--rebuild]

Needs raw/options_merged/{SYMBOL}_{YEAR}.parquet (all WEEK1 windows of a year in one file).
Writes options_scan.csv (every setup), options_random.csv (buying at random as the yardstick) and
options_combos.csv (a slower candle's state as a filter for a faster candle's trigger).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_lab.alphas101.backtest import percentile
from strategy_lab.alphas101.data import intraday, load_daily, minutes
from strategy_lab.alphas101.formulas import ALPHAS, Alphas
from strategy_lab.alphas101.options import (
    MINUTES, SIDES, day_outcomes, day_panels, entries, join_days, merged_files, minute_of, option_chart, pick,
    trade_stats,
)
from strategy_lab.config import load_settings, load_strategy_config, root_path

T: dict = {}          # per symbol: tables shared with the worker processes


def build(raw: Path, symbol: str, cfg: dict) -> dict:
    """Outcome tables and the option charts of every usable day of one symbol."""
    sym = cfg["symbols"][symbol]
    m = minutes(raw, symbol, load_daily(raw, symbol))
    index_days = m.index[::MINUTES].normalize()
    spot = dict(zip(index_days, m["close"].to_numpy().reshape(-1, MINUTES)))
    days, tab, charts, strikes, closes = [], {s: [] for s in SIDES}, {s: [] for s in SIDES}, [], []
    for f in merged_files(raw, symbol):
        for day, panel in day_panels(pd.read_parquet(f), spot, sym["step"], cfg["gap_time_value"]):
            ks, cs = {}, {}
            for side in SIDES:
                p = panel[side]
                tab[side].append(day_outcomes(p, side, spot[day], cfg, sym))
                k, a = option_chart(p, side, spot[day][0], sym["step"], cfg["strike_itm"])
                charts[side].append(a)
                ks[side], cs[side] = k, dict(zip(p.strikes.tolist(), p.close[:, -1]))
            days.append(day)
            strikes.append(ks)
            closes.append(cs)
    out = {"days": np.array(days, "datetime64[ns]"), "index_days": index_days.to_numpy()}
    for side in SIDES:
        for key in ("net", "exit", "rupees", "modelled"):
            out[f"{side}_{key}"] = np.stack([t[key] for t in tab[side]], axis=1)      # exits x days x 375
        gaps = np.zeros(len(days))
        for i in range(1, len(days)):
            before, now = closes[i - 1][side].get(strikes[i][side]), charts[side][i][0, 0]
            # after an expiry the nearest contract is a new one: its previous close is not in the files
            expired = closes[i - 1][side] and _expired(closes[i - 1], spot[days[i - 1]][-1])
            if before and before > 0 and not expired and now > 0:
                gaps[i] = np.log(now / before)
        out[f"{side}_chart"] = join_days(charts[side], gaps)
    return out


def _expired(closes: dict, spot: float) -> bool:
    """At 15:29 on expiry day the at-the-money call and put are worth almost nothing together."""
    both = set(closes["CE"]) & set(closes["PE"])
    if not both:
        return True
    k = min(both, key=lambda x: abs(x - spot))
    return (closes["CE"][k] + closes["PE"][k]) / spot < 0.0025


def option_bars(chart: np.ndarray, size: int) -> pd.DataFrame:
    a = chart.reshape(5, -1, size)
    return pd.DataFrame({"open": a[0, :, 0], "high": a[1].max(1), "low": a[2].min(1), "close": a[3, :, -1],
                         "volume": a[4].sum(1)})


def _pct(bars: pd.DataFrame, n: int, window: int) -> np.ndarray:
    return percentile(Alphas(bars, window).compute(n), window).to_numpy()


def states(symbol: str, chart: str, size: int, n: int, cfg: dict) -> dict:
    """{(level, direction): list of per-candle states}; index: one series, option: one per side."""
    t, w = T[symbol], cfg["rank_window"]
    if chart == "index":
        p = _pct(t["index_bars"][size], n, w).reshape(len(t["index_days"]), -1)[t["day_pos"]].ravel()
        return {(lv, d): [(np.where(p >= x, 1, np.where(p <= 1 - x, -1, 0)) * s).astype(np.int8)]
                for lv, x in cfg["levels"].items() for d, s in cfg["directions"].items()}
    out = {}
    ps = [_pct(t["option_bars"][side, size], n, w) for side in SIDES]
    for lv, x in cfg["levels"].items():
        for d, s in cfg["directions"].items():
            on = [(p >= x if s > 0 else p <= 1 - x) for p in ps]
            out[lv, d] = [on[0].astype(np.int8), -on[1].astype(np.int8)]
    return out


def candidates(state: list[np.ndarray], size: int, cfg: dict) -> np.ndarray:
    first, last = minute_of(cfg["first_entry"]), minute_of(cfg["last_entry"])
    g = [entries(s, MINUTES // size, size, first, last) for s in state]
    # an option chart that turns OFF gives no trade; a call and a put at the same minute cancel out
    return g[0] if len(g) == 1 else np.where((g[0] > 0) & (g[1] < 0), 0, np.maximum(g[0], 0) + np.minimum(g[1], 0)).astype(np.int8)


def run_trades(symbol: str, cand: np.ndarray, e: int, cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = T[symbol]
    tr = pick(cand, t["CE_exit"][e], t["PE_exit"][e], cfg["max_trades_per_day"])
    d, m, ce = tr[:, 0], tr[:, 1], tr[:, 2] > 0
    net, rs = (np.where(ce, t[f"CE_{k}"][e, d, m], t[f"PE_{k}"][e, d, m]) for k in ("net", "rupees"))
    return tr, net, rs


def periods(symbol: str, cfg: dict, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s, day = cfg["symbols"][symbol], T[symbol]["days"][d]
    live = day >= np.datetime64(s["start"])
    return live & (day < np.datetime64(s["split"])), live & (day >= np.datetime64(s["split"]))


def measure(symbol: str, cand: np.ndarray, e: int, cfg: dict) -> dict:
    tr, net, rs = run_trades(symbol, cand, e, cfg)
    a, b = periods(symbol, cfg, tr[:, 0])
    row = trade_stats(net[a | b], rs[a | b])
    row |= {f"first_{k}": v for k, v in trade_stats(net[a], rs[a]).items()}
    row |= {f"second_{k}": v for k, v in trade_stats(net[b], rs[b]).items()}
    row["call_share"] = (tr[a | b, 2] > 0).mean() if (a | b).any() else np.nan
    return row


def _job(job) -> list[dict]:
    cfg, symbol, chart, size, n = job
    rows = []
    for (lv, d), st in states(symbol, chart, size, n, cfg).items():
        cand = candidates(st, size, cfg)
        for e, name in enumerate(cfg["targets"]):
            rows.append({"symbol": symbol, "chart": chart, "candle": size, "alpha": n, "level": lv,
                         "direction": d, "target": name, **measure(symbol, cand, e, cfg)})
    return rows


def _chance_job(job) -> list[np.ndarray]:
    """Average trade (%) of one formula's setups when its signals are moved by whole days, one column a shift."""
    cfg, shifts, symbol, chart, size, n = job
    rows = []
    for st in states(symbol, chart, size, n, cfg).values():
        cand = candidates(st, size, cfg)
        moved = [np.roll(cand, k, axis=0) for k in shifts]
        for e in range(len(cfg["targets"])):
            row = []
            for c in moved:
                tr, net, _ = run_trades(symbol, c, e, cfg)
                a, b = periods(symbol, cfg, tr[:, 0])
                x = net[a | b]
                row.append((x.mean() * 100 if len(x) else np.nan, net[a].mean() * 100 if a.any() else np.nan,
                            net[b].mean() * 100 if b.any() else np.nan, (x > 0).mean() if len(x) else np.nan))
            rows.append(np.array(row, dtype=np.float32))
    return rows


def random_buying(cfg: dict) -> pd.DataFrame:
    """Average result of buying a call or a put at every allowed minute."""
    rows, a, b = [], minute_of(cfg["first_entry"]), minute_of(cfg["last_entry"])
    for s, t in T.items():
        idx = np.arange(len(t["days"]))
        for label, keep in zip(("first", "second"), periods(s, cfg, idx)):
            for e, name in enumerate(cfg["targets"]):
                for side in SIDES:
                    x = t[f"{side}_net"][e][keep, a:b + 1].ravel()
                    x = x[~np.isnan(x)]
                    rows.append({"symbol": s, "period": label, "target": name, "side": side, "entries": len(x),
                                 "win": (x > 0).mean(), "avg_pct": x.mean() * 100,
                                 "modelled_exit": t[f"{side}_modelled"][e][keep, a:b + 1].mean()})
    return pd.DataFrame(rows)


def _combo(job) -> list[dict]:
    """Fast trigger, allowed only while the slow candle's last closed state points the same way."""
    cfg, symbol, slow, fast = job
    (sc, ss, sn, sl, sd), (fc, fs, fn, fl, fd) = slow, fast
    st = states(symbol, sc, ss, sn, cfg)[sl, sd]
    st = st[0] if len(st) == 1 else np.sign(st[0] + st[1]).astype(np.int8)
    known = np.zeros((len(T[symbol]["days"]), MINUTES), np.int8)
    s = st.reshape(len(known), -1)
    for i in range(s.shape[1]):                      # state of slow candle i is known from its close on
        known[:, (i + 1) * ss:(i + 2) * ss] = s[:, [i]]
    cand = candidates(states(symbol, fc, fs, fn, cfg)[fl, fd], fs, cfg)
    cand = np.where(cand == known, cand, 0).astype(np.int8)
    return [{"symbol": symbol, "slow": "/".join(map(str, slow)), "fast": "/".join(map(str, fast)), "target": name,
             **measure(symbol, cand, e, cfg)} for e, name in enumerate(cfg["targets"])]


def shortlist(scan: pd.DataFrame, candles, k: int, cfg: dict) -> list[tuple]:
    """Best setups by t-value in NIFTY's FIRST period only; one entry per formula, chart and candle."""
    x = scan[(scan["symbol"] == "NIFTY") & scan["candle"].isin(candles) & (scan["first_trades"] >= cfg["min_trades"])]
    x = x.sort_values("first_t", ascending=False).drop_duplicates(["chart", "candle", "alpha"]).head(k)
    return [tuple(r) for r in x[["chart", "candle", "alpha", "level", "direction"]].itertuples(index=False)]


def load_tables(raw: Path, out: Path, cfg: dict, rebuild: bool) -> None:
    for s in cfg["symbols"]:
        cache = out / f"options_{s}.npz"
        if rebuild or not cache.exists():
            np.savez(cache, **build(raw, s, cfg))
        with np.load(cache) as z:
            t = {k: z[k] for k in z.files}
        m = minutes(raw, s, load_daily(raw, s))
        t["index_bars"] = {c: intraday(m, c) for c in cfg["candles"]}
        t["option_bars"] = {(side, c): option_bars(t[f"{side}_chart"], c) for side in SIDES for c in cfg["candles"]}
        t["day_pos"] = np.searchsorted(t["index_days"], t["days"])
        T[s] = t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=root_path(load_settings()["paths"]["raw_dir"]))
    ap.add_argument("--out", type=Path, default=root_path(load_settings()["paths"]["reports_dir"]) / "alphas101")
    ap.add_argument("--rebuild", action="store_true", help="recompute the cached outcome tables")
    ap.add_argument("--shifts", type=int, default=0, help="chance test: copies of every setup on other days")
    ap.add_argument("--gap-time-value", type=float, help="override gap_time_value")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = load_strategy_config("alphas101_options")
    if a.gap_time_value is not None:
        cfg["gap_time_value"] = a.gap_time_value
    load_tables(a.raw, a.out, cfg, a.rebuild)
    random_buying(cfg).to_csv(a.out / "options_random.csv", index=False)
    jobs = [(cfg, s, ch, c, n) for s in cfg["symbols"] for ch in cfg["charts"] for c in cfg["candles"] for n in ALPHAS]
    with ProcessPoolExecutor() as ex:
        scan = pd.DataFrame([r for rows in ex.map(_job, jobs, chunksize=4) for r in rows])
        scan.to_csv(a.out / "options_scan.csv", index=False)
        if a.shifts:                         # rows in the order of options_scan.csv: average, first, second, win
            days = min(len(t["days"]) for t in T.values())
            shifts = np.linspace(20, days - 20, a.shifts).astype(int)
            rows = ex.map(_chance_job, [(cfg, shifts, *j[1:]) for j in jobs], chunksize=4)
            np.save(a.out / "options_chance.npy", np.stack([r for x in rows for r in x]))
        slow, fast = shortlist(scan, [15], 15, cfg), shortlist(scan, [3, 5], 15, cfg)
        combos = [(cfg, s, x, y) for s in cfg["symbols"] for x in slow for y in fast]
        pd.DataFrame([r for rows in ex.map(_combo, combos, chunksize=4) for r in rows]).to_csv(
            a.out / "options_combos.csv", index=False)
    print(f"{len(scan)} setups, {len(combos) * len(cfg['targets'])} combinations -> {a.out}")


if __name__ == "__main__":
    main()
