"""Brief v2: lot-normalised filter selection, Experiments A-E, bull + bear (+ SAR) portfolio, report_v2.html.

    python -m strategy_lab.quantman.run_v2 [--workers 6] [--out quantman_st_rsi_r1/v2]

Uses only cached data. Every variant is a full event-loop re-run (blocked signals let later same-day signals trade).
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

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

GUARDS4 = "guards.active=[F1_EXHAUST, F2_MIDDAY, F3_WEEKEND, F4_GAP_RED]"
BEAR = ["strategy.direction=bear"]


def long_pe(strike: str, sl: float = 0.25, lots: int = 4) -> list[str]:
    return [f"legs.pe={{side: BUY, lots: {lots}, sl_pct: {sl}, strike: {strike}}}", "legs.ce.lots=0"]


EXP_A = {"A0 baseline (copy-9)": [], "A F1_EXHAUST": ["guards.active=[F1_EXHAUST]"], "A F2_MIDDAY": ["guards.active=[F2_MIDDAY]"],
         "A F3_WEEKEND": ["guards.active=[F3_WEEKEND]"], "A F4_GAP_RED": ["guards.active=[F4_GAP_RED]"],
         "A F5_DTE1": ["guards.active=[F5_DTE1]"], "A F1+F2+F3+F4": [GUARDS4]}
EXP_B = {"B1 baseline: SELL 2 PE + BUY 4 CE, Rs 250": [],
         "B2 ATM synthetic: SELL 2 ATM PE + BUY 4 ATM CE": ["legs.pe.strike=atm", "legs.ce.strike=atm"],
         "B3 ITM-1 synthetic: SELL 2 PE ATM+50 + BUY 4 CE ATM-50": ["legs.pe.strike=itm1", "legs.ce.strike=itm1"],
         "B4 pure long CE ATM (4 lots)": ["legs.pe.lots=0", "legs.ce.strike=atm"],
         "B5 pure long CE ITM-1 (4 lots)": ["legs.pe.lots=0", "legs.ce.strike=itm1"],
         "B6 pure short PE ATM (4 lots)": ["legs.ce.lots=0", "legs.pe.lots=4", "legs.pe.strike=atm"]}
EXP_C = {}
for g_lab, g in (("raw", []), ("guarded", [GUARDS4])):
    EXP_C[f"C1 long PE ATM, SL25, {g_lab}"] = BEAR + long_pe("atm") + g
    EXP_C[f"C2 long PE ITM-1, SL25, {g_lab}"] = BEAR + long_pe("itm1") + g
    EXP_C[f"C3 long PE Rs 250, SL25, {g_lab}"] = BEAR + long_pe("premium") + g
    EXP_C[f"C4 mirror: SELL 2 ATM CE + BUY 4 ATM PE, {g_lab}"] = BEAR + long_pe("atm")[:1] + [
        "legs.ce={side: SELL, lots: 2, sl_pct: 0.25, strike: atm}"] + g
    EXP_C[f"C5 long PE ATM, SL30, {g_lab}"] = BEAR + long_pe("atm", 0.30) + g
EXP_E = {"E1 ST_TIGHTEN_50 (MFE 50 pts -> ST(10,1))": ["exit.trail.mode=st_tighten", "exit.trail.trigger=pts", "exit.trail.trigger_value=50"],
         "E2a ST_TIGHTEN_ATR (MFE 7.5 x ATR -> ST(10,1))": ["exit.trail.mode=st_tighten", "exit.trail.trigger=atr", "exit.trail.trigger_value=7.5"],
         "E2b ST_TIGHTEN_PCT (MFE 0.25% -> ST(10,1))": ["exit.trail.mode=st_tighten", "exit.trail.trigger=pct", "exit.trail.trigger_value=0.25"],
         "E3 BREAKEVEN_SPOT (MFE 50 -> floor entry+10)": ["exit.trail.mode=breakeven", "exit.trail.trigger=pts", "exit.trail.trigger_value=50"]}
SAR = {f"D SAR long PE {k}, exit {x}": BEAR + long_pe(k) + (["exit.tp_pivot=true"] if x == "ST or TP at pivot P" else [])
       for k in ("atm", "itm1") for x in ("ST", "ST or TP at pivot P")}
SLIPS = [0.5, 1.0, 1.5, 2.0]

M = None


def _init():
    global M
    M = E.prepare(load_config())


def _job(spec):
    key, ov, filters = spec
    cfg = load_config(ov)
    t = E.run(cfg, M, A.predicate(filters) if filters else None)
    return key, t, M.gaps.frame()


def run_many(specs, workers):
    out, gaps = {}, []
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for key, t, g in ex.map(_job, specs):
            out[key] = t
            gaps.append(g)
            print(f"  {key}: {len(t)} trades", flush=True)
    return out, gaps


# ------------------------------------------------------------------ metrics
def period(t, lo, hi):
    if t.empty:
        return t
    d = pd.to_datetime(t["Date"])
    return t[(d >= lo) & (d <= hi)]


def metrics(t: pd.DataFrame, col: str = "Net P&L") -> dict:
    if t.empty:
        return {"Trades": 0}
    s, p = R.summary(t, col), R.summary(t.assign(**{"Net Pts": t[col] / t["Lot size"]}), "Net Pts")
    return {"Trades": s["Trades"], "Win %": s["Win %"], "Net Rs": round(s["Net profit"]), "Net Pts": round(p["Net profit"], 1),
            "PF Rs": s["Profit factor"], "PF Pts": p["Profit factor"], "Max DD Rs": round(s["Max drawdown"]),
            "Max DD Pts": round(p["Max drawdown"], 1), "DD days": s["Max DD days (peak to recovery)"],
            "Ret/MaxDD": s["Return / max DD"], "Avg loss Rs": round(s["Avg loss"])}


def table(runs: dict, periods: dict, col: str = "Net P&L") -> pd.DataFrame:
    rows = []
    for lab, t in runs.items():
        for p, (lo, hi) in periods.items():
            rows.append({"Variant": lab, "Period": p, **metrics(period(t, lo, hi), col)})
    return pd.DataFrame(rows)


def wide(tab: pd.DataFrame, cols=("Net Rs", "Net Pts", "PF Pts", "Win %", "Max DD Rs", "DD days")) -> pd.DataFrame:
    w = tab.pivot(index="Variant", columns="Period", values=list(cols))
    w.columns = [f"{p} {c}" for c, p in w.columns]
    order = [f"{p} {c}" for p in ("IS", "OOS", "ALL") for c in cols]
    return w[order].reindex(tab["Variant"].unique()).reset_index()


def better(t: pd.DataFrame, base: pd.DataFrame, periods: dict) -> bool:
    """Improves Net Pts and PF Pts versus base in both IS and OOS."""
    for p in ("IS", "OOS"):
        a, b = metrics(period(t, *periods[p])), metrics(period(base, *periods[p]))
        if not a.get("Trades") or a["Net Pts"] <= b["Net Pts"] or a["PF Pts"] <= b["PF Pts"]:
            return False
    return True


def daily(t: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    if t.empty:
        return pd.DataFrame(0.0, index=days, columns=["Net P&L", "Net Pts"])
    g = t.assign(D=pd.to_datetime(t["Date"])).groupby("D")[["Net P&L", "Net Pts"]].sum()
    return g.reindex(days, fill_value=0.0)


def daily_metrics(x: pd.Series) -> dict:
    eq = x.cumsum()
    peak = eq.cummax().clip(lower=0)
    dd = peak - eq
    tr = dd.idxmax() if len(dd) else None
    pk = eq.loc[:tr].idxmax() if tr is not None and eq.loc[:tr].max() > 0 else x.index[0]
    rec = eq.loc[tr:][eq.loc[tr:] >= peak.loc[tr]]
    end = rec.index[0] if len(rec) else x.index[-1]
    act = x[x != 0]
    w, lo = act[act > 0].sum(), -act[act < 0].sum()
    return {"Net": round(x.sum()), "Active days": len(act), "Win days %": round(100 * (act > 0).mean(), 1),
            "PF (daily)": round(w / lo, 2) if lo else np.nan, "Max DD": round(dd.max()), "Max DD days": int((end - pk).days),
            "Ret/MaxDD": round(x.sum() / dd.max(), 2) if dd.max() else np.nan}


def big_winner_check(base: pd.DataFrame, runs: dict, thr: float = 50000) -> pd.DataFrame:
    days = set(base.loc[base["Net P&L"] > thr, "Date"].astype(str))
    rows = []
    for lab, t in runs.items():
        on = t[t["Date"].astype(str).isin(days)]
        rows.append({"Variant": lab, "Trades > Rs 50k": int((t["Net P&L"] > thr).sum()),
                     "Rs in trades > 50k": round(t.loc[t["Net P&L"] > thr, "Net P&L"].sum()),
                     f"Net on the {len(days)} base big-winner days": round(on["Net P&L"].sum()),
                     "Base on those days": round(base.loc[base["Date"].astype(str).isin(days), "Net P&L"].sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="quantman_st_rsi_r1/v2")
    ap.add_argument("--reuse", action="store_true", help="reuse cached stage-1 runs (stage1.pkl)")
    a = ap.parse_args()
    t0 = time.time()
    cfg = load_config()
    out = D.reports_dir(cfg) / a.out
    (out / "trades").mkdir(parents=True, exist_ok=True)
    periods = {"IS": tuple(cfg["analysis"]["in_sample"]), "OOS": tuple(cfg["analysis"]["out_sample"]),
               "ALL": (cfg["period"]["start"], cfg["period"]["end"])}

    # ---- stage 1: every experiment variant
    specs = [(k, v, None) for k, v in {**EXP_A, **{k: v for k, v in EXP_B.items() if v}, **EXP_C, **EXP_E}.items()]
    cache = out / "stage1.pkl"
    if a.reuse and cache.exists():
        runs, gaps = pd.read_pickle(cache)
    else:
        print(f"stage 1: {len(specs)} runs", flush=True)
        runs, gaps = run_many(specs, a.workers)
        pd.to_pickle((runs, gaps), cache)
    base = runs["A0 baseline (copy-9)"]
    runs[list(EXP_B)[0]] = base
    print(f"stage 1 done {time.time() - t0:.0f}s", flush=True)

    m = E.prepare(cfg)
    base_f = A.add_features(base, m)

    # ---- section 0: filter selection on Rs and Pts, OOS ranking
    scr = A.screen(base_f, cfg)
    f_specs = [(f"0 OOS-ranked #{i + 1}: {f.name}", [], [f]) for i, f in enumerate(scr["top"])]
    if scr["best_pair"]:
        f_specs.append((f"0 best OOS pair: {scr['best_pair'][0].name} + {scr['best_pair'][1].name}", [], scr["best_pair"]))

    # ---- selection rules for the portfolio's bull leg (gate: better Net Pts and PF Pts than baseline in IS and OOS)
    def pick(group: dict) -> str | None:
        ok = [k for k in group if k in runs and runs[k] is not base and better(runs[k], base, periods)]
        return max(ok, key=lambda k: metrics(period(runs[k], *periods["IS"]))["Net Pts"]) if ok else None

    g_pick, e_pick = pick(EXP_A), pick(EXP_E)
    b_real = {k: (runs[k], 1.5 if k == list(EXP_B)[0] else 0.5) for k in EXP_B}
    composite = [] + (EXP_A[g_pick] if g_pick else []) + (EXP_E[e_pick] if e_pick else [])
    itm1 = EXP_B["B3 ITM-1 synthetic: SELL 2 PE ATM+50 + BUY 4 CE ATM-50"]
    stage2 = f_specs + ([("P best bull composite", composite, None)] if composite else []) + \
        [("P best bull composite, ITM-1 synthetic", composite + itm1, None)]
    print(f"stage 2: {len(stage2)} runs (guards: {g_pick}, trail: {e_pick})", flush=True)
    runs2, g2 = run_many(stage2, a.workers) if stage2 else ({}, [])
    gaps += g2
    runs.update(runs2)
    bull_best_key = "P best bull composite" if composite else "A0 baseline (copy-9)"
    bull_best = runs[bull_best_key]

    # ---- Experiment D: SAR after losing bull trades (baseline triggers)
    sar_runs = {}
    for k, ov in SAR.items():
        sar_runs[k] = E.run_sar(load_config(ov), m, base)
        print(f"  {k}: {len(sar_runs[k])} trades", flush=True)

    # ---- Experiment B: slippage grid + margin
    b_rows = []
    for k in EXP_B:
        t = runs[k]
        cap = t["Capital est"]
        for s in SLIPS:
            tt = t.assign(**{"Net P&L": E.renet(t, cfg, s)})
            tt["Net Pts"] = tt["Net P&L"] / tt["Lot size"]
            for p in ("IS", "OOS", "ALL"):
                mm = metrics(period(tt, *periods[p]))
                b_rows.append({"Structure": k, "Slippage pts": s, "Period": p, **mm,
                               "Median capital Rs": round(cap.median()), "P95 capital Rs": round(cap.quantile(.95)),
                               "Net Rs / P95 capital per yr %": round(100 * mm["Net Rs"] / cap.quantile(.95) /
                                                                       (6 if p == "ALL" else 3), 1) if mm.get("Trades") else np.nan})
    b_grid = pd.DataFrame(b_rows)
    b_live = pd.concat([b_grid[(b_grid["Structure"] == k) & (b_grid["Slippage pts"] == s)] for k, (_, s) in b_real.items()])
    b_pick_ok = [k for k in EXP_B if k != list(EXP_B)[0] and all(
        b_live[(b_live.Structure == k) & (b_live.Period == p)]["PF Rs"].iloc[0] >
        b_live[(b_live.Structure == list(EXP_B)[0]) & (b_live.Period == p)]["PF Rs"].iloc[0] and
        b_live[(b_live.Structure == k) & (b_live.Period == p)]["Ret/MaxDD"].iloc[0] >
        b_live[(b_live.Structure == list(EXP_B)[0]) & (b_live.Period == p)]["Ret/MaxDD"].iloc[0] for p in ("IS", "OOS"))]

    # ---- best bear (positive IS and OOS, highest ALL PF Pts) and best SAR
    def pick_pos(group: dict) -> str | None:
        ok = [k for k, t in group.items() if not t.empty and all(metrics(period(t, *periods[p])).get("PF Pts", 0) > 1
                                                                   for p in ("IS", "OOS"))]
        return max(ok, key=lambda k: metrics(group[k])["PF Pts"]) if ok else None

    bear_key = pick_pos({k: runs[k] for k in EXP_C})
    bear_show = bear_key or max(EXP_C, key=lambda k: metrics(runs[k])["PF Pts"])      # shown even if it failed the gate
    bear_lab = "Bear" if bear_key else "Bear (failed gate, info only)"
    sar_key = pick_pos(sar_runs)
    sar_on_best = E.run_sar(load_config(SAR[sar_key]), m, bull_best) if sar_key else pd.DataFrame()

    # ---- portfolio
    days = pd.DatetimeIndex([d for d in m.days])
    bull_itm1 = runs["P best bull composite, ITM-1 synthetic"]
    sar_itm1 = E.run_sar(load_config(SAR[sar_key]), m, bull_itm1) if sar_key else pd.DataFrame()
    bull_15 = bull_best.assign(**{"Net P&L": E.renet(bull_best, cfg, 1.5)})
    bull_15["Net Pts"] = bull_15["Net P&L"] / bull_15["Lot size"]
    base_15 = base.assign(**{"Net P&L": E.renet(base, cfg, 1.5)})
    base_15["Net Pts"] = base_15["Net P&L"] / base_15["Lot size"]
    legs = {"Baseline bull (copy-9)": daily(base, days), "Baseline bull @1.5 pt slippage": daily(base_15, days),
            "Bull": daily(bull_best, days), "Bull @1.5 pt slippage": daily(bull_15, days),
            "Bull ITM-1 synthetic": daily(bull_itm1, days), bear_lab: daily(runs[bear_show], days),
            "SAR": daily(sar_on_best, days), "SAR after ITM-1 bull": daily(sar_itm1, days)}
    legs["Bull + SAR"] = legs["Bull"] + legs["SAR"]
    legs["Bull + Bear + SAR"] = legs["Bull + SAR"] + legs[bear_lab]
    legs["Bull ITM-1 + SAR"] = legs["Bull ITM-1 synthetic"] + legs["SAR after ITM-1 bull"]
    port_rows, year_rows = [], []
    for lab, dd in legs.items():
        for p, (lo, hi) in periods.items():
            x = dd.loc[lo:hi]
            port_rows.append({"Book": lab, "Period": p, **daily_metrics(x["Net P&L"]), "Net Pts": round(x["Net Pts"].sum(), 1)})
        y = dd["Net P&L"].groupby(dd.index.year).sum().round()
        year_rows.append({"Book": lab, **{str(k): v for k, v in y.items()}, "Total": round(dd["Net P&L"].sum())})
    port, years = pd.DataFrame(port_rows), pd.DataFrame(year_rows)
    bb, br = legs["Bull"]["Net P&L"], legs[bear_lab]["Net P&L"]
    both = (bb != 0) & (br != 0)
    corr = pd.DataFrame([{"Measure": "Daily P&L correlation, all trading days (0 = no trade)", "Value": round(bb.corr(br), 3)},
                         {"Measure": "Daily P&L correlation, days both legs traded", "Value": round(bb[both].corr(br[both]), 3) if both.sum() > 2 else np.nan},
                         {"Measure": "Days both legs traded", "Value": int(both.sum())},
                         {"Measure": "Monthly P&L correlation", "Value": round(bb.resample("ME").sum().corr(br.resample("ME").sum()), 3)}])
    fig, ax = plt.subplots(figsize=(12, 6))
    for lab in ("Baseline bull (copy-9)", "Bull", "Bull ITM-1 synthetic", bear_lab, "SAR", "Bull + SAR", "Bull + Bear + SAR"):
        ax.plot(legs[lab].index, legs[lab]["Net P&L"].cumsum() / 1e5, label=lab, lw=2.2 if "+" in lab else 1.2,
                ls="--" if lab.startswith("Baseline") else "-")
    ax.set_ylabel("Cumulative net P&L (Rs lakh, historical lots)")
    ax.set_title(f"Bull = baseline + {g_pick} + {e_pick}\nBear = {bear_show}; SAR = {sar_key}", fontsize=9)
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "equity_v2_portfolio.png", dpi=110)
    plt.close(fig)

    # ---- tables
    tab_a = table({k: runs[k] for k in EXP_A}, periods)
    rem_rows = []
    feats = [{c[2:]: v for c, v in r.items() if c.startswith("f_")} for r in base_f.to_dict("records")]
    for gid in ("F1_EXHAUST", "F2_MIDDAY", "F3_WEEKEND", "F4_GAP_RED", "F5_DTE1"):
        gc = load_config([f"guards.active=[{gid}]"])
        blk = pd.Series([E.guard_blocks(gc, f) is not None for f in feats], index=base_f.index)
        rr = runs[f"A {gid}"]
        for p, (lo, hi) in periods.items():
            bp, sel = period(base_f, lo, hi), blk[period(base_f, lo, hi).index]
            x = bp.loc[sel, "Net P&L"]
            rem_rows.append({"Guard": gid, "Period": p, "Base trades blocked": int(sel.sum()),
                             "Blocked trades net Rs": round(x.sum()), "Blocked trades net Pts": round(bp.loc[sel, "Net Pts"].sum(), 1),
                             "Blocked trades PF": round(x[x > 0].sum() / -x[x <= 0].sum(), 2) if (x <= 0).any() else np.nan,
                             "Removal-only net change Rs": round(-x.sum()),
                             "Re-run net change Rs": round(period(rr, lo, hi)["Net P&L"].sum() - bp["Net P&L"].sum()),
                             "Replacement trades taken": int(len(period(rr, lo, hi)) - (len(bp) - sel.sum()))})
    tab_a_rem = pd.DataFrame(rem_rows)
    tab_0 = table({"A0 baseline (copy-9)": base, **{k: runs[k] for k, _, _ in f_specs}}, periods)
    tab_c = table({k: runs[k] for k in EXP_C}, periods)
    tab_d = table(sar_runs, periods)
    sar_impact = pd.DataFrame([{"SAR variant": k, **{f"{p} {c}": v for p, (lo, hi) in periods.items()
                                for c, v in (("bull net", round(period(base, lo, hi)["Net P&L"].sum())),
                                             ("bull+SAR net", round(period(base, lo, hi)["Net P&L"].sum() +
                                                                    (period(t, lo, hi)["Net P&L"].sum() if len(t) else 0))))}}
                               for k, t in sar_runs.items()])
    tab_e = table({"A0 baseline (copy-9)": base, **{k: runs[k] for k in EXP_E}}, periods)
    big = big_winner_check(base, {"A0 baseline (copy-9)": base, **{k: runs[k] for k in EXP_E}})
    exit_mix = pd.DataFrame({k: runs[k]["Exit reason"].value_counts() for k in ["A0 baseline (copy-9)", *EXP_E]}).fillna(0).astype(int)
    exit_mix = exit_mix.reset_index().rename(columns={"index": "Exit reason"})
    gaps_all = pd.concat(gaps + [m.gaps.frame()]).drop_duplicates()

    for name, df in {"exp0_filter_screen": scr["table"], "exp0_reruns": tab_0, "expA_guards": tab_a, "expA_removal_vs_rerun": tab_a_rem, "expB_slippage_grid": b_grid,
                     "expB_live_comparison": b_live, "expC_bear": tab_c, "expD_sar": tab_d, "expD_sar_impact": sar_impact,
                     "expE_trailing": tab_e, "expE_big_winners": big, "expE_exit_mix": exit_mix, "portfolio": port,
                     "portfolio_by_year": years, "portfolio_correlation": corr, "data_gaps": gaps_all}.items():
        df.to_csv(out / f"{name}.csv", index=False)
    for k, t in {**runs, **sar_runs, "P SAR on best bull": sar_on_best}.items():
        if len(t):
            fn = "".join(ch if ch.isalnum() else "_" for ch in k)[:80]
            t.drop(columns=[c for c in ("_sig_ts", "_exit_ts") if c in t]).to_csv(out / "trades" / f"{fn}.csv", index=False)

    picks = pd.DataFrame([
        {"Choice": "Guard set (Exp A)", "Picked": g_pick or "none", "Rule": "beats baseline on Net Pts and PF Pts in IS and OOS; highest IS Net Pts"},
        {"Choice": "Trailing exit (Exp E)", "Picked": e_pick or "none", "Rule": "same rule"},
        {"Choice": "Structure (Exp B)", "Picked": ", ".join(b_pick_ok) or "keep baseline structure",
         "Rule": "PF and Ret/MaxDD above baseline-at-1.5pt in IS and OOS at 0.5 pt (reported, not merged into the bull composite)"},
        {"Choice": "Bull leg in portfolio", "Picked": bull_best_key, "Rule": "baseline + picked guard set + picked trailing exit"},
        {"Choice": "Bear leg (Exp C)", "Picked": bear_key or f"none passed; shown for information: {bear_show}",
         "Rule": "PF Pts > 1 in IS and OOS; highest ALL PF Pts"},
        {"Choice": "SAR (Exp D)", "Picked": sar_key or "none", "Rule": "same rule; triggers re-derived from the portfolio's bull leg"}])
    picks.to_csv(out / "portfolio_picks.csv", index=False)
    pickle_obj = {"runs": runs, "sar": sar_runs, "sar_best": sar_on_best, "screen": scr, "picks": picks}
    pd.to_pickle(pickle_obj, out / "v2_results.pkl")
    print(f"done {time.time() - t0:.0f}s -> {out}")
    print(picks.to_string(index=False))


if __name__ == "__main__":
    main()
