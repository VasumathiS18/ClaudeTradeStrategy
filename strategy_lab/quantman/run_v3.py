"""Brief v3: Option A (bull ITM-1) live-readiness audits + Option B (non-mirror long PUT) with go/no-go gates.

    python -m strategy_lab.quantman.run_v3 [--workers 6] [--reuse] [--report-only]

Writes reports/quantman_st_rsi_r1/v3_final/: optA_plateau.csv, optA_structures.csv, optA_risk_audit.csv (+ detail CSVs),
optB_bear_grid.csv, portfolio_v3.csv, equity_v3_final.png, report_v3_final.html. Every decision rule is applied in code
and printed, so the picks can be traced.
"""
import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from strategy_lab.quantman import analysis as A
from strategy_lab.quantman import data as D
from strategy_lab.quantman import engine as E
from strategy_lab.quantman import load_config
from strategy_lab.quantman import report as R
from strategy_lab.quantman.run_v2 import daily, daily_metrics, metrics, period, run_many, wide

LIVE_LOT, YEARS, TOL = 65, 5.96, 0.02
ITM1 = ["legs.pe.strike=itm1", "legs.ce.strike=itm1"]
ROLL = ["legs.expiry_day_rule=roll"]
SAR_REF = ["strategy.direction=bear", "legs.pe={side: BUY, lots: 4, sl_pct: 0.25, strike: itm1}", "legs.ce.lots=0", "exit.tp_pivot=P"]


def guards(n):
    return ["guards.active=[F3_WEEKEND]"] if n is None else ["guards.active=[F1_EXHAUST, F3_WEEKEND]", f"guards.st_age_max={n}"]


def e3(mfe=50, off=10):
    return ["exit.trail.mode=breakeven", "exit.trail.trigger=pts", f"exit.trail.trigger_value={mfe}", f"exit.trail.breakeven_offset={off}"]


def opt_a(n=34, mfe=50, off=10, long_ce=False, roll=False):
    return ITM1 + guards(n) + e3(mfe, off) + (["legs.pe.lots=0"] if long_ce else []) + (ROLL if roll else [])


F1_GRID = [25, 30, 34, 40, 45, 50, None]
E3_GRID = [(m, o) for m in (40, 50, 60) for o in (5, 10, 15)]
BASE_A = "A1 unguarded ITM-1 synthetic"
SYN, LCE = "A ITM-1 synthetic F1+E3+F3", "A pure long CE ITM-1 F1+E3+F3"
B_SETUPS = {"PIVOT_MOM": "bear_pivot_mom", "ORB15": "bear_orb15", "ORB30": "bear_orb30"}
B_INSTR = {"ATM PE SL25": ("atm", 0.25), "ITM-1 PE SL25": ("itm1", 0.25), "ATM PE SL30": ("atm", 0.30)}
B_EXITS = {"EXIT_ST": None, "EXIT_S1_TP": "pivot", "EXIT_RR_15": 1.5, "EXIT_RR_20": 2.0}


def b_spec(setup, strike, sl, ex):
    tp = f", tp_pct: {round(ex * sl, 4)}" if isinstance(ex, float) else ""
    return (["strategy.direction=bear", f"strategy.setup={setup}", "guards.active=[F3_WEEKEND]", "legs.ce.lots=0",
             f"legs.pe={{side: BUY, lots: 4, sl_pct: {sl}, strike: {strike}{tp}}}"] + (["exit.tp_pivot=S1S2"] if ex == "pivot" else []))


def specs() -> dict:
    s = {BASE_A: ITM1}
    for n in F1_GRID:
        s[f"A1 F1={n} E3=50/10"] = opt_a(n)
    for m_, o in E3_GRID:
        if (m_, o) != (50, 10):
            s[f"A1 F1=34 E3={m_}/{o}"] = opt_a(34, m_, o)
    s[LCE] = opt_a(long_ce=True)
    s[SYN + ", roll"] = opt_a(roll=True)
    s[LCE + ", roll"] = opt_a(long_ce=True, roll=True)
    for sn, setup in B_SETUPS.items():
        for iname, (strike, sl) in B_INSTR.items():
            for xn, ex in B_EXITS.items():
                s[f"B {sn} | {iname} | {xn}"] = b_spec(setup, strike, sl, ex)
    return s


def at_slip(t: pd.DataFrame, cfg: dict, slip: float) -> pd.DataFrame:
    if t.empty or slip == cfg["costs"]["slippage_pts"]:
        return t
    x = t.assign(**{"Net P&L": E.renet(t, cfg, slip)})
    x["Net Pts"] = x["Net P&L"] / x["Lot size"]
    return x


def pts_dd(t: pd.DataFrame) -> float:
    eq = t["Net Pts"].cumsum()
    return float((eq.cummax().clip(lower=0) - eq).max())


def live_capital(t: pd.DataFrame, cfg: dict) -> float:
    """P95 capital per trade at today's lot (65) on 2026 trades: long legs = premium, short legs = 9% of notional."""
    x = t[pd.to_datetime(t["Date"]) >= "2026-01-01"]
    x = x if len(x) else t
    cap = np.zeros(len(x))
    for side in ("PE", "CE"):
        if f"{side} entry" not in x:
            continue
        lots = x[f"{side} lots"].fillna(0).to_numpy(float)
        short = (x[f"{side} side"] == "SELL").to_numpy()
        prem = x[f"{side} entry"].fillna(0).to_numpy(float)
        cap += np.where(short, cfg["margin"]["short_pct_of_notional"] * x["Spot at entry"].to_numpy(float), prem) * lots * LIVE_LOT
    return float(np.quantile(cap, .95))


def profile(lab: str, t: pd.DataFrame, cfg: dict, periods: dict, slip: float) -> dict:
    x = at_slip(t, cfg, slip)
    row = {"Variant": lab, "Slippage pts": slip}
    for p, (lo, hi) in periods.items():
        mm = metrics(period(x, lo, hi))
        for k in ("Trades", "Net Rs", "Net Pts", "PF Pts", "Win %", "Max DD Rs", "Ret/MaxDD"):
            row[f"{p} {k}"] = mm.get(k)
    cap, dd65 = live_capital(x, cfg), pts_dd(x) * LIVE_LOT
    row.update({"Max DD Pts": round(pts_dd(x), 1), "Live P95 capital Rs (lot 65)": round(cap),
                "Live max DD Rs (lot 65)": round(dd65), "Capital + 2x max DD Rs": round(cap + 2 * dd65),
                "Live net per year Rs (lot 65)": round(x["Net Pts"].sum() * LIVE_LOT / YEARS),
                "Annualised ROC % (on capital + 2x DD)": round(100 * x["Net Pts"].sum() * LIVE_LOT / YEARS / (cap + 2 * dd65), 1)})
    return row


def plateau(runs: dict, periods: dict) -> tuple[pd.DataFrame, int, tuple]:
    base = {p: metrics(period(runs[BASE_A], *periods[p]))["PF Pts"] for p in ("IS", "OOS")}
    rows = []
    for n in F1_GRID:
        k = f"A1 F1={n} E3=50/10"
        rows.append({"Sweep": "F1", "F1 max candles": n, "E3 MFE": 50, "E3 floor": 10, "key": k})
    for m_, o in E3_GRID:
        k = "A1 F1=34 E3=50/10" if (m_, o) == (50, 10) else f"A1 F1=34 E3={m_}/{o}"
        rows.append({"Sweep": "E3", "F1 max candles": 34, "E3 MFE": m_, "E3 floor": o, "key": k})
    df = pd.DataFrame(rows)
    for p in ("IS", "OOS"):
        df[f"{p} PF Pts"] = [metrics(period(runs[k], *periods[p]))["PF Pts"] for k in df["key"]]
        df[f"{p} Net Pts"] = [metrics(period(runs[k], *periods[p]))["Net Pts"] for k in df["key"]]
        df[f"Baseline {p} PF Pts"] = base[p]
    df["Beats baseline IS & OOS"] = (df["IS PF Pts"] > base["IS"]) & (df["OOS PF Pts"] > base["OOS"])
    df["min(IS, OOS) PF Pts"] = df[["IS PF Pts", "OOS PF Pts"]].min(axis=1)
    # F1: neighbourhood = the value and its neighbours in the sweep; pick the best neighbourhood mean (None excluded)
    f1 = df[df["Sweep"] == "F1"].reset_index(drop=True)
    sc = {}
    for i in range(len(f1) - 1):                                   # last row is None
        nb = f1.iloc[max(i - 1, 0):min(i + 2, len(f1) - 1)]
        sc[f1.at[i, "F1 max candles"]] = (nb["min(IS, OOS) PF Pts"].mean(), nb["Beats baseline IS & OOS"].mean())
    # centre of plateau: interior points only (both neighbours inside the sweep); keep the incumbent (34) unless
    # another interior point's neighbourhood mean beats it by more than TOL (differences below that are noise)
    interior = list(f1["F1 max candles"].iloc[1:len(f1) - 2])
    n_best = max(interior, key=lambda k: sc[k][0])
    if sc[n_best][0] - sc[34][0] <= TOL:
        n_best = 34
    n_best = int(n_best)
    e = df[df["Sweep"] == "E3"]
    sc3 = {}
    ms, os_ = [40, 50, 60], [5, 10, 15]
    for m_, o in E3_GRID:
        nb = e[e["E3 MFE"].isin(ms[max(ms.index(m_) - 1, 0):ms.index(m_) + 2]) & e["E3 floor"].isin(os_[max(os_.index(o) - 1, 0):os_.index(o) + 2])]
        sc3[(m_, o)] = (nb["min(IS, OOS) PF Pts"].mean(), nb["Beats baseline IS & OOS"].mean())
    e_best = (50, 10)                                           # the only interior point of a 3 x 3 grid
    df["Neighbourhood mean min PF"] = [sc.get(r["F1 max candles"], (np.nan,))[0] if r["Sweep"] == "F1" else sc3[(r["E3 MFE"], r["E3 floor"])][0]
                                       for _, r in df.iterrows()]
    df["Neighbourhood share beating baseline"] = [sc.get(r["F1 max candles"], (np.nan, np.nan))[1] if r["Sweep"] == "F1"
                                                  else sc3[(r["E3 MFE"], r["E3 floor"])][1] for _, r in df.iterrows()]
    return df.drop(columns="key").round(3), n_best, e_best


def risk_audit(t: pd.DataFrame, cfg: dict, periods: dict) -> dict:
    t = t.copy()
    t["Rs @65"] = t["Net Pts"] * LIVE_LOT
    t["Comment"] = t.apply(A.comment, axis=1)
    loss = (t["Net P&L"] <= 0).to_numpy()
    best_n = best_rs = cur_n = 0
    cur_rs = worst_streak_rs = 0.0
    run_rs = []
    for i, l in enumerate(loss):
        if l:
            cur_n += 1
            cur_rs += t["Rs @65"].iloc[i]
        else:
            cur_n, cur_rs = 0, 0.0
        if cur_n > best_n:
            best_n, best_rs = cur_n, cur_rs
        worst_streak_rs = min(worst_streak_rs, cur_rs)
    d = pd.to_datetime(t["Date"])
    day = t.groupby(d)[["Net P&L", "Rs @65", "Net Pts"]].sum()
    worst5 = t.nsmallest(5, "Net Pts")[["Date", "Weekday", "DTE", "Entry time", "Exit time(s)", "Exit reason", "Net P&L", "Net Pts",
                                        "Rs @65", "Spot max down", "VIX", "Comment"]]
    mon = t.groupby(d.dt.to_period("M"))[["Net P&L", "Rs @65"]].sum()
    wk = t.groupby(d.dt.to_period("W"))[["Rs @65"]].sum()["Rs @65"]
    intra = []
    for _, g in t.groupby(d.dt.to_period("M")):
        eq = g["Rs @65"].cumsum()
        intra.append(float((eq.cummax().clip(lower=0) - eq).max()))
    eq = t["Rs @65"].cumsum()
    dd65 = float((eq.cummax().clip(lower=0) - eq).max())
    risk_pts = t["Risk at SL"] / t["Lot size"]
    slip = pd.DataFrame([{"Slippage pts": s, "Period": p, **metrics(period(at_slip(t, cfg, s), *periods[p]))}
                         for s in (0.5, 1.0, 1.5) for p in ("IS", "OOS", "ALL")])
    summary = {
        "Trades": len(t), "Max consecutive losses": best_n, "Rs @65 lost in that streak": round(best_rs),
        "Worst losing-streak Rs @65 (any length)": round(worst_streak_rs),
        "Worst single trade Rs @65": round(t["Rs @65"].min()), "P99 trade loss Rs @65": round(t["Rs @65"].quantile(.01)),
        "Median planned risk if both SLs hit, Rs @65": round(risk_pts.median() * LIVE_LOT),
        "P95 planned risk if both SLs hit, Rs @65": round(risk_pts.quantile(.95) * LIVE_LOT),
        "Worst day Rs @65": round(day["Rs @65"].min()), "Worst week Rs @65": round(wk.min()),
        "P05 week Rs @65": round(wk.quantile(.05)), "Worst month Rs @65": round(mon["Rs @65"].min()),
        "Worst intra-month drawdown Rs @65": round(max(intra)), "Best month Rs @65": round(mon["Rs @65"].max()),
        "Median month Rs @65": round(mon["Rs @65"].median()), "Months": len(mon),
        "Profitable months %": round(100 * (mon["Rs @65"] > 0).mean(), 1),
        "Max drawdown Rs @65": round(dd65), "Max drawdown Rs (historical lots)": round(R.summary(t, "Net P&L")["Max drawdown"]),
    }
    summary.update({
        "KILL: daily circuit breaker Rs @65 (flatten, stop for the day; 1.1x worst backtest day)": round(-1.1 * day["Rs @65"].min(), -3),
        "KILL: weekly loss limit Rs @65 (no new entries until next week; ~worst backtest week)": round(-1.0 * wk.min(), -3),
        "KILL: drawdown review at Rs @65 (1.0x backtest max DD)": round(dd65, -3),
        "KILL: drawdown stop at Rs @65 (1.5x backtest max DD; pause and re-test)": round(1.5 * dd65, -3),
        "KILL: losing-streak review after N losses (backtest max + 2)": best_n + 2,
    })
    bins = pd.cut(mon["Rs @65"], [-1e9, -50000, -20000, 0, 20000, 50000, 100000, 1e9],
                  labels=["< -50k", "-50k..-20k", "-20k..0", "0..20k", "20k..50k", "50k..100k", "> 100k"])
    dist = bins.value_counts().reindex(bins.cat.categories).rename_axis("Month P&L Rs @65").reset_index(name="Months")
    monthly = mon.reset_index().rename(columns={"Date": "Month"})
    monthly["Month"] = monthly["Month"].astype(str)
    return {"summary": summary, "worst5": worst5, "monthly": monthly, "dist": dist, "slip": slip}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--out", default="quantman_st_rsi_r1/v3_final")
    a = ap.parse_args()
    t0 = time.time()
    cfg = load_config()
    out = D.reports_dir(cfg) / a.out
    (out / "trades").mkdir(parents=True, exist_ok=True)
    periods = {"IS": tuple(cfg["analysis"]["in_sample"]), "OOS": tuple(cfg["analysis"]["out_sample"]),
               "ALL": (cfg["period"]["start"], cfg["period"]["end"])}
    sp = specs()
    cache = out / "runs.pkl"
    if a.reuse and cache.exists():
        runs, gaps = pd.read_pickle(cache)
    else:
        print(f"stage 1: {len(sp)} runs", flush=True)
        runs, gaps = run_many([(k, v, None) for k, v in sp.items()], a.workers)
        pd.to_pickle((runs, gaps), cache)
    runs[SYN] = runs["A1 F1=34 E3=50/10"]
    print(f"stage 1 done {time.time() - t0:.0f}s", flush=True)

    # ---- A1 plateau
    plat, n_best, e_best = plateau(runs, periods)
    share_f1 = plat.loc[plat["Sweep"] == "F1", "Beats baseline IS & OOS"].mean()
    share_e3 = plat.loc[plat["Sweep"] == "E3", "Beats baseline IS & OOS"].mean()
    print(f"A1: F1 sweep {share_f1:.0%} beat baseline, best centre {n_best}; E3 sweep {share_e3:.0%}, best centre {e_best}")

    # ---- A2 structures (0.5 / 1.0 pt) and A3 expiry rule
    struct_rows = []
    for lab in (BASE_A, SYN, LCE, SYN + ", roll", LCE + ", roll"):
        for s in (0.5, 1.0):
            struct_rows.append(profile(lab, runs[lab], cfg, periods, s))
    structs = pd.DataFrame(struct_rows)
    g = lambda lab, s, c: structs.loc[(structs.Variant == lab) & (structs["Slippage pts"] == s), c].iloc[0]
    votes = {"ALL Ret/MaxDD @0.5": g(SYN, .5, "ALL Ret/MaxDD") >= g(LCE, .5, "ALL Ret/MaxDD"),
             "OOS PF Pts @1.0": g(SYN, 1.0, "OOS PF Pts") >= g(LCE, 1.0, "OOS PF Pts"),
             "Annualised ROC @0.5": g(SYN, .5, "Annualised ROC % (on capital + 2x DD)") >= g(LCE, .5, "Annualised ROC % (on capital + 2x DD)")}
    winner = SYN if sum(votes.values()) >= 2 else LCE
    roll_wins = (g(winner + ", roll", .5, "ALL Ret/MaxDD") > g(winner, .5, "ALL Ret/MaxDD") and
                 g(winner + ", roll", .5, "OOS PF Pts") > g(winner, .5, "OOS PF Pts"))
    final_key = winner + (", roll" if roll_wins else "")
    print(f"A2 votes (True = synthetic): {votes} -> {winner}; A3 roll better on both: {roll_wins} -> final {final_key}")

    # ---- final Option A: re-run if the plateau centre differs from 34 / 50 / 10
    final_ov = opt_a(n_best, *e_best, long_ce=(winner == LCE), roll=roll_wins)
    if (n_best, e_best) != (34, (50, 10)):
        r2, g2 = run_many([("A FINAL", final_ov, None)], 1)
        runs["A FINAL"], gaps = r2["A FINAL"], gaps + g2
    else:
        runs["A FINAL"] = runs[final_key]
    fa = runs["A FINAL"]
    m = E.prepare(cfg)
    audit = risk_audit(fa, cfg, periods)

    # ---- Option B grid + gates
    fa_days = pd.DatetimeIndex(m.days)
    a_daily = daily(fa, fa_days)
    a_dm = daily_metrics(a_daily["Net P&L"])
    sar = E.run_sar(load_config(SAR_REF), m, fa)
    rows = []
    for k in [k for k in sp if k.startswith("B ")] + ["SAR reference (ITM-1 PE, TP at P) after Option A"]:
        t = sar if k.startswith("SAR") else runs[k]
        r = {"Variant": k}
        for p, (lo, hi) in periods.items():
            mm = metrics(period(t, lo, hi))
            for c in ("Trades", "Net Rs", "Net Pts", "PF Pts", "Win %", "Max DD Rs"):
                r[f"{p} {c}"] = mm.get(c)
        yrs = pd.to_datetime(t["Date"]).dt.year.value_counts() if len(t) else pd.Series(dtype=int)
        r["Min trades in a year"] = int(yrs.reindex(range(2021, 2027), fill_value=0).min())
        o10 = metrics(period(at_slip(t, cfg, 1.0), *periods["OOS"])) if len(t) else {}
        r["OOS PF Pts @1.0pt"] = o10.get("PF Pts")
        r["OOS Net Rs @1.0pt"] = o10.get("Net Rs")
        comb = daily_metrics((a_daily + daily(t, fa_days))["Net P&L"])
        r.update({"Combined net Rs": comb["Net"], "Combined Ret/MaxDD": comb["Ret/MaxDD"], "Combined DD days": comb["Max DD days"],
                  "Combined PF (daily)": comb["PF (daily)"]})
        r["G1 PF Pts >= 1.25 IS & OOS"] = bool((r["IS PF Pts"] or 0) >= 1.25 and (r["OOS PF Pts"] or 0) >= 1.25)
        r["G2 >= 120 trades, >= 20 every year"] = bool((r["ALL Trades"] or 0) >= 120 and r["Min trades in a year"] >= 20)
        r["G3 OOS PF >= 1.15 @1.0pt"] = bool((r["OOS PF Pts @1.0pt"] or 0) >= 1.15 and (r["OOS Net Rs @1.0pt"] or 0) > 0)
        r["G4 adds to Option A"] = bool(comb["Net"] > a_dm["Net"] and (comb["Ret/MaxDD"] > a_dm["Ret/MaxDD"] or
                                        (comb["Max DD days"] < a_dm["Max DD days"] and comb["PF (daily)"] >= 1.60)))
        r["ALL gates"] = r["G1 PF Pts >= 1.25 IS & OOS"] and r["G2 >= 120 trades, >= 20 every year"] and \
            r["G3 OOS PF >= 1.15 @1.0pt"] and r["G4 adds to Option A"]
        rows.append(r)
    bgrid = pd.DataFrame(rows)
    passing = bgrid[bgrid["ALL gates"] & bgrid["Variant"].str.startswith("B ")]
    b_key = passing.sort_values("Combined Ret/MaxDD", ascending=False)["Variant"].iloc[0] if len(passing) else None
    b_show = b_key or bgrid[bgrid["Variant"].str.startswith("B ")].sort_values("ALL PF Pts", ascending=False)["Variant"].iloc[0]
    print(f"B: {int(bgrid['ALL gates'].sum())} variants pass all gates; pick {b_key}; shown {b_show}")

    # ---- portfolio
    books = {"Option A (final)": a_daily, f"Option B: {b_show}" + ("" if b_key else " (NO-GO, info)"): daily(runs[b_show], fa_days),
             "SAR reference": daily(sar, fa_days)}
    bl = list(books)[1]
    books["A + B"] = books["Option A (final)"] + books[bl]
    books["A + SAR"] = books["Option A (final)"] + books["SAR reference"]
    books["v1 baseline copy-9 (Rs 250)"] = daily(pd.read_pickle(D.reports_dir(cfg) / "quantman_st_rsi_r1/v2/stage1.pkl")[0]["A0 baseline (copy-9)"], fa_days)
    prow, yrow = [], []
    for lab, dd in books.items():
        for p, (lo, hi) in periods.items():
            x = dd.loc[lo:hi]
            prow.append({"Book": lab, "Period": p, **daily_metrics(x["Net P&L"]), "Net Pts": round(x["Net Pts"].sum(), 1),
                         "Net Rs @65": round(x["Net Pts"].sum() * LIVE_LOT)})
        y = dd["Net P&L"].groupby(dd.index.year).sum().round()
        yrow.append({"Book": lab, **{str(k): v for k, v in y.items()}, "Total": round(dd["Net P&L"].sum())})
    port, years = pd.DataFrame(prow), pd.DataFrame(yrow)
    ab, bb = books["Option A (final)"]["Net P&L"], books[bl]["Net P&L"]
    both = (ab != 0) & (bb != 0)
    corr = {"daily (all days)": round(ab.corr(bb), 3), "days both traded": round(ab[both].corr(bb[both]), 3) if both.sum() > 2 else None,
            "days both traded (n)": int(both.sum()), "monthly": round(ab.resample("ME").sum().corr(bb.resample("ME").sum()), 3)}
    fig, ax = plt.subplots(figsize=(12, 6))
    for lab in ("v1 baseline copy-9 (Rs 250)", "Option A (final)", bl, "SAR reference", "A + B"):
        ax.plot(books[lab].index, books[lab]["Net P&L"].cumsum() / 1e5, label=lab, lw=2.2 if lab in ("Option A (final)", "A + B") else 1.1,
                ls="--" if lab.startswith("v1") else "-")
    ax.set_ylabel("Cumulative net P&L (Rs lakh, historical lots, 0.5 pt slippage)")
    ax.set_title("v3 final: Option A = " + final_key.replace("A ", "") + f" (F1<={n_best}, E3 {e_best[0]}/+{e_best[1]})", fontsize=10)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "equity_v3_final.png", dpi=110)
    plt.close(fig)

    # ---- write
    plat.to_csv(out / "optA_plateau.csv", index=False)
    structs.to_csv(out / "optA_structures.csv", index=False)
    pd.DataFrame({"Metric": list(audit["summary"]), "Value": list(audit["summary"].values())}).to_csv(out / "optA_risk_audit.csv", index=False)
    audit["worst5"].to_csv(out / "optA_worst5_days.csv", index=False)
    audit["monthly"].to_csv(out / "optA_monthly.csv", index=False)
    audit["dist"].to_csv(out / "optA_monthly_distribution.csv", index=False)
    audit["slip"].to_csv(out / "optA_slippage_stress.csv", index=False)
    bgrid.to_csv(out / "optB_bear_grid.csv", index=False)
    port.to_csv(out / "portfolio_v3.csv", index=False)
    years.to_csv(out / "portfolio_v3_by_year.csv", index=False)
    decisions = {"A1 F1 sweep share beating baseline": round(share_f1, 3), "A1 E3 sweep share beating baseline": round(share_e3, 3),
                 "A1 F1 centre": n_best, "A1 E3 centre": list(e_best), "A2 votes (True = synthetic)": votes, "A2 winner": winner,
                 "A3 roll better on Ret/MaxDD and OOS PF": roll_wins, "Final Option A": final_key, "Final overrides": final_ov,
                 "Option B pick": b_key, "Option B shown": b_show, "Bull/bear correlation": corr,
                 "Option A daily metrics": a_dm}
    (out / "decisions.json").write_text(json.dumps(decisions, indent=1, default=str))
    for k, t in {"A_FINAL": fa, "SAR_reference": sar, **{k: runs[k] for k in (SYN, LCE, b_show)}}.items():
        if len(t):
            fn = "".join(ch if ch.isalnum() else "_" for ch in k)[:80]
            t.drop(columns=[c for c in ("_sig_ts", "_exit_ts") if c in t]).to_csv(out / "trades" / f"{fn}.csv", index=False)
    pd.concat(gaps).drop_duplicates().to_csv(out / "data_gaps.csv", index=False)
    print(json.dumps(decisions, indent=1, default=str))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
