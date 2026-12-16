"""Learn trend / momentum rules for the ORB breakout from winners vs losers, then test them honestly.

    python -m strategy_lab.run_orb_rules            # uses cached candidates if present (--rebuild)

Steps
 1. Candidates: every W1 / W2 breakout signal 2020-12..2026-12 with its outcome for each exit
    (HOLD, TP30..TP60), plus spot-3min trend/momentum features at the signal and regime tags.
 2. Learn (2020-12..2023 only): winners vs losers per feature, quintile tables, and a logistic
    regression of win/loss on the standardized features.
 3. Rule search: every combination of up to 3 pre-listed conditions x window x exit is run through
    the real trading state (one position at a time, <= 3 a day); the best by net profit on
    2020-12..2023 (>= 150 trades) is then checked untouched on 2024..2026.
 4. Walk-forward: for each year 2022..2026 the best rule on all earlier years is applied to that year.
 5. The chosen rule is sized with the capital-scaling rule (Rs 2.5L, 10% of the last 50k level).
"""
import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize

from strategy_lab.analytics.orb_features import FEATURES, bar_indicators, signal_features
from strategy_lab.analytics.portfolio import scaled
from strategy_lab.analytics.report import write_report
from strategy_lab.config import CONFIG_DIR, load_settings, root_path
from strategy_lab.data.expiry import SPECIAL_SESSIONS
from strategy_lab.data.fetch import load_daily, load_intraday
from strategy_lab.engine.orb import candidates, select, size_and_cost
from strategy_lab.regimes.intraday import clean_spot, to_3min
from strategy_lab.run_options_edge import daily_context
from strategy_lab.run_options_strategy import day_tags

TRAIN_END, TEST_START = "2023-12-31", "2024-01-01"

CONDITIONS = {
    "supertrend": lambda f: f["st_aligned"] == 1,
    "close>MA20": lambda f: f["ma20_aligned"] == 1,
    "close>MA50": lambda f: f["ma50_aligned"] == 1,
    "MA20>MA50": lambda f: f["ma_stack"] == 1,
    "MA20 rising": lambda f: f["ma20_slope_bps"] > 0,
    "RSI>50": lambda f: f["rsi_aligned"] > 0,
    "ADX>=20": lambda f: f["adx"] >= 20,
    "ROC5>0": lambda f: f["roc5_bps"] > 0,
    "strong bar": lambda f: f["bar_body"] >= 0.5,
    "break<=1ATR": lambda f: f["break_atr"] <= 1.0,
    "daily low vol": lambda f: f["daily_vol"] == "LOW",                 # regime: a pinch of salt
    "intraday trend not against": lambda f: ~(((f["opt"] == "CE") & (f["trend_regime"] == "DOWN")) |
                                              ((f["opt"] == "PE") & (f["trend_regime"] == "UP"))),
    "no expiry day": lambda f: ~f["expiry_day"],
}


# ------------------------------------------------------------------ candidates
def _work(args):
    path, spot1, cfg, start, end = args
    panel = pd.read_parquet(path)
    out = []
    for d, day in panel.groupby(panel["ts"].dt.normalize()):
        if d.date() in SPECIAL_SESSIONS or not (start <= d <= end):
            continue
        s1 = spot1[spot1.index.normalize() == d]
        if len(s1) < 300:
            continue
        try:
            out.append((d, candidates(s1, to_3min(s1), day, cfg, modes=["BREAKOUT"])))
        except Exception as e:
            print(f"  skip {d.date()}: {e!r}", flush=True)
    return out


def build_candidates(symbol: str, cfg: dict, rebuild: bool) -> pd.DataFrame:
    settings = load_settings()
    raw = root_path(settings["paths"]["raw_dir"])
    cache = raw.parent / "derived" / f"orb_candidates_{symbol}.parquet"
    if cache.exists() and not rebuild:
        return pd.read_parquet(cache)
    start, end = pd.Timestamp("2020-12-01"), pd.Timestamp("2026-12-31")
    daily = load_daily(symbol, refresh=False)
    days = [d for d in daily.index if d >= pd.Timestamp("2020-10-01") and d.date() not in SPECIAL_SESSIONS]
    spot1 = clean_spot(load_intraday(symbol, refresh=False), days)
    files = sorted((raw / "options" / symbol / "WEEK1").glob("*.parquet"))
    jobs = [(f, spot1[(spot1.index >= pd.Timestamp(f.stem)) & (spot1.index < pd.Timestamp(f.stem) + pd.Timedelta(days=5))],
             cfg, start, end) for f in files]
    parts, seen = [], set()
    with ProcessPoolExecutor() as ex:
        for res in ex.map(_work, jobs, chunksize=4):
            for d, c in res:
                if d not in seen and not c.empty:
                    seen.add(d)
                    parts.append(c)
    cand = pd.concat(parts, ignore_index=True)

    ind = bar_indicators(to_3min(spot1))
    sig = cand.drop_duplicates(["date", "window", "sig_no"])[["date", "window", "sig_no", "t_sig", "opt",
                                                               "box_high", "box_low", "spot"]]
    feats = pd.concat([sig[["date", "window", "sig_no"]], signal_features(sig, ind)], axis=1)
    cand = cand.merge(feats, on=["date", "window", "sig_no"], how="left")
    reg = pd.read_parquet(raw.parent / "derived" / f"intraday_regime_{symbol}.parquet")
    cand = cand.join(reg[["vol_regime", "trend_regime", "iv_regime"]], on="t_sig")
    cand["daily_vol"] = cand["date"].map(daily_context(symbol)["vol"])
    cand["expiry_day"] = cand["date"].map(day_tags(symbol)["expiry_day"]).fillna(False).astype(bool)
    cand.to_parquet(cache)
    return cand


# ------------------------------------------------------------------ learning
def logit(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    Xb = np.c_[np.ones(len(X)), X]

    def nll(w):
        z = Xb @ w
        return np.sum(np.logaddexp(0, z) - y * z) + l2 * np.sum(w[1:] ** 2) / 2

    def grad(w):
        p = 1 / (1 + np.exp(-(Xb @ w)))
        g = Xb.T @ (p - y)
        g[1:] += l2 * w[1:]
        return g

    return minimize(nll, np.zeros(Xb.shape[1]), jac=grad, method="L-BFGS-B").x


def learn_tables(c: pd.DataFrame, chg: dict, p: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Signal-level study on W2 + W1 HOLD candidates (every signal, fixed Rs 25k)."""
    h = size_and_cost(c[c["exit"] == "HOLD"], p["capital"], p["lot_size"], chg)
    h["win"] = (h["R_net"] > 0).astype(float)
    h["half"] = np.where(h["date"] <= TRAIN_END, "H1", "H2")
    wl = h[h["half"] == "H1"].groupby("win")[FEATURES].mean().T
    wl.columns = ["losers_mean", "winners_mean"]
    qrows = []
    for feat in FEATURES:
        x = h[feat]
        if x.nunique() <= 2:
            b = x
        else:
            edges = np.unique(np.nanquantile(x[h["half"] == "H1"], [0, .2, .4, .6, .8, 1]))
            b = pd.cut(x, edges, include_lowest=True, duplicates="drop").astype(str)
        for (q, half), g in h.groupby([b, "half"]):
            qrows.append({"feature": feat, "bucket": q, "half": half, "n": len(g), "win_%": 100 * g["win"].mean(),
                          "avg_R": g["R_net"].mean()})
    qt = pd.DataFrame(qrows).pivot_table(index=["feature", "bucket"], columns="half", values=["n", "win_%", "avg_R"])
    coefs = {}
    for half in ("H1", "H2"):
        g = h[h["half"] == half].dropna(subset=FEATURES)
        X = g[FEATURES].to_numpy(float)
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1
        coefs[half] = logit((X - mu) / sd, g["win"].to_numpy())[1:]
    co = pd.DataFrame(coefs, index=FEATURES)
    co["same_sign"] = np.sign(co["H1"]) == np.sign(co["H2"])
    return wl.join(co), qt, h


# ------------------------------------------------------------------ rule search
def _stats(tr: pd.DataFrame) -> dict:
    if tr.empty:
        return {"trades": 0, "win_%": np.nan, "avg_R": np.nan, "net_rs": 0.0, "PF": np.nan}
    w, l = tr.loc[tr["net"] > 0, "net"].sum(), -tr.loc[tr["net"] <= 0, "net"].sum()
    return {"trades": len(tr), "win_%": 100 * (tr["net"] > 0).mean(), "avg_R": tr["R_net"].mean(),
            "net_rs": tr["net"].sum(), "PF": w / l if l > 0 else np.nan}


def search(c: pd.DataFrame, chg: dict, p: dict, max_k: int = 3) -> tuple[pd.DataFrame, dict]:
    masks = {k: fn(c).fillna(False).to_numpy(bool) for k, fn in CONDITIONS.items()}
    combos = [()] + [cb for k in range(1, max_k + 1) for cb in itertools.combinations(CONDITIONS, k)]
    rows, trades_by = [], {}
    year = c["date"].dt.year.to_numpy()
    for (w, ex), idx in c.groupby(["window", "exit"]).groups.items():
        sub = c.loc[idx]
        for cb in combos:
            take = np.ones(len(sub), bool)
            for k in cb:
                take &= masks[k][c.index.get_indexer(idx)]
            tr = select(sub, take, p["max_trades_per_day"])
            tr = size_and_cost(tr, p["capital"], p["lot_size"], chg)
            name = " + ".join(cb) if cb else "(no filter)"
            trades_by[(w, ex, name)] = tr
            r = {"window": w, "exit": ex, "rule": name, "k": len(cb)}
            for lab, sel in (("H1", tr["date"] <= TRAIN_END), ("H2", tr["date"] >= TEST_START)):
                r.update({f"{k}_{lab}": v for k, v in _stats(tr[sel]).items()})
            for y, g in tr.groupby(tr["date"].dt.year):
                r[f"net_{y}"] = g["net"].sum()
                r[f"n_{y}"] = len(g)
            rows.append(r)
    return pd.DataFrame(rows), trades_by


def walk_forward(res: pd.DataFrame, trades_by: dict, years=range(2022, 2027), min_per_year: int = 50) -> tuple:
    picks, oos = [], []
    for y in years:
        prior = [c for c in res.columns if c[:4] == "net_" and c[4:].isdigit() and int(c[4:]) < y]
        nprior = [c.replace("net_", "n_") for c in prior]
        tr_net = res[prior].fillna(0).sum(axis=1)
        tr_n = res[nprior].fillna(0).sum(axis=1)
        ok = tr_n >= min_per_year * len(prior)
        best = res[ok].assign(train_net=tr_net[ok]).sort_values("train_net", ascending=False).iloc[0]
        t = trades_by[(best["window"], best["exit"], best["rule"])]
        t = t[t["date"].dt.year == y]
        picks.append({"test_year": y, "window": best["window"], "exit": best["exit"], "rule": best["rule"],
                      "train_net": best["train_net"], **{f"{k}_test": v for k, v in _stats(t).items()}})
        oos.append(t)
    return pd.DataFrame(picks), pd.concat(oos, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NIFTY")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--max-k", type=int, default=3)
    a = ap.parse_args()
    settings = load_settings()
    chg = settings["options"]["charges"]
    cfg = yaml.safe_load(open(CONFIG_DIR / "orb.yaml", encoding="utf-8"))
    p = cfg["params"]
    c = build_candidates(a.symbol, cfg, a.rebuild)
    c = c[c["date"] >= "2020-12-01"].reset_index(drop=True)
    print(f"{len(c)} candidate rows, {c.drop_duplicates(['date', 'window', 'sig_no']).shape[0]} signals", flush=True)

    out = root_path(settings["paths"]["reports_dir"]) / f"orb_rules_{a.symbol}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)

    wl, qt, h = learn_tables(c, chg, p)
    wl.to_csv(out / "winners_vs_losers.csv")
    qt.to_csv(out / "feature_buckets.csv")
    print("\n[Learn 2020-12..2023] winners vs losers (all breakout signals, HOLD) + logistic coefficients")
    print(f"signals H1 {int((h['half'] == 'H1').sum())}, win rate {100 * h.loc[h['half'] == 'H1', 'win'].mean():.1f}%")
    print(wl.round(3).to_string())

    res, trades_by = search(c, chg, p, a.max_k)
    res.to_csv(out / "rule_search.csv", index=False)
    train = res[res["trades_H1"] >= 150].sort_values("net_rs_H1", ascending=False)
    cols = ["window", "exit", "rule", "trades_H1", "win_%_H1", "avg_R_H1", "net_rs_H1",
            "trades_H2", "win_%_H2", "avg_R_H2", "net_rs_H2", "PF_H2"]
    print(f"\n[Rule search] {len(res)} rule x window x exit variants. Top 15 by 2020-23 profit, then 2024-26 untouched:")
    print(train[cols].head(15).round(3).to_string(index=False))
    base = res[(res["rule"] == "(no filter)")][cols]
    print("\nNo-filter baselines")
    print(base.round(3).to_string(index=False))

    picks, oos = walk_forward(res, trades_by)
    picks.to_csv(out / "walk_forward.csv", index=False)
    print("\n[Walk-forward] best rule on all earlier years, applied to the next year")
    print(picks.round(3).to_string(index=False))
    s = _stats(oos)
    print(f"walk-forward out-of-sample total: {s['trades']} trades, win {s['win_%']:.1f}%, "
          f"avg {s['avg_R']:.3f}R, net Rs {s['net_rs']:,.0f}")

    best = train.iloc[0]
    chosen = trades_by[(best["window"], best["exit"], best["rule"])]
    port = scaled(chosen, chg, 250_000, 0.10, 50_000, p["lot_size"])
    port.to_parquet(out / "chosen_trades_scaled.parquet")
    m = write_report(port, 250_000, f"{a.symbol} ORB {best['window']} {best['exit']}: {best['rule']}", out)
    oos_port = scaled(oos, chg, 250_000, 0.10, 50_000, p["lot_size"])
    (out / "walk_forward_oos").mkdir(exist_ok=True)
    m2 = write_report(oos_port, 250_000, f"{a.symbol} ORB walk-forward (out-of-sample 2022-26)", out / "walk_forward_oos")
    print(f"\nChosen (2020-23 best): {best['window']} {best['exit']} | {best['rule']}")
    for k, v in m.items():
        print(f"  {k:38s} {v}")
    print("\nWalk-forward out-of-sample portfolio (Rs 2.5L, scaled)")
    for k, v in m2.items():
        print(f"  {k:38s} {v}")
    print(f"\nReport: {out}")


if __name__ == "__main__":
    main()
