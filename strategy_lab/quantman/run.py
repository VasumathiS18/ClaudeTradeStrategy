"""Quantman replica: reconcile, report, loss analysis and filters in one run.

    python -m strategy_lab.quantman.run [--set legs.ce.lots=1 ...] [--roll] [--out NAME]

Writes to <main checkout>/reports/quantman_st_rsi_r1/ (or --out): trades.csv / trades.html, summary.csv,
breakdown_*.csv, reconciliation*.csv, filters.csv, verdict.csv, whipsaw_*.csv, data_gaps.csv, equity.png, report.html.
"""
import argparse
import dataclasses
import time

import numpy as np
import pandas as pd

from strategy_lab.quantman import analysis as A
from strategy_lab.quantman import data as D
from strategy_lab.quantman import engine as E
from strategy_lab.quantman import load_config
from strategy_lab.quantman import report as R

QUANTMAN = {
    "copy-9": {"start": "2021-01-01", "lots": (2, 4), "Net profit": 2372376.5, "Trades": 617, "Wins:Losses": "323:294",
               "Win %": 52.35, "Gross profit": 5140005, "Gross loss": 2767628.5, "Profit factor": 1.86, "Max drawdown": 129558},
    "copy-8": {"start": "2023-01-02", "lots": (1, 1), "Net profit": 447645.25, "Trades": 390, "Wins:Losses": "199:191",
               "Win %": 51.03, "Gross profit": 1068616, "Gross loss": 620971, "Profit factor": 1.72, "Max drawdown": 39354},
}
Q9_YEARS = {2021: (847886, 396350), 2022: (1089829, 485413), 2023: (718796, 399191), 2024: (863824, 602433),
            2025: (973576, 463970), 2026: (646093, 420270)}
SAMPLES = [("2026-12-11", "14:06", "14:33", -5242.25), ("2026-12-08", "09:21", "10:42", 16380),
           ("2026-12-03", "09:18", "09:40 / 09:42", -7943), ("2026-11-25", "10:21", "12:06", 8414.25)]
TRADE_COLS = ["T.Id", "Date", "Weekday", "DTE", "Entry time", "Exit time(s)", "Exit reason", "Duration (min)", "Spot at entry",
              "R1", "SuperTrend", "RSI at entry", "% gap at open", "Spot dist above R1 (%)", "Spot dist above ST (%)", "BB %b",
              "VIX", "Lot size", "PE strike", "PE entry", "PE exit", "PE exit time", "CE strike", "CE entry", "CE exit",
              "CE exit time", "PE P&L", "CE P&L", "Gross P&L", "Charges", "Slippage", "Net P&L", "Cumulative P&L", "Result",
              "Result (gross)", "Comment", "Expiry", "PE lots", "CE lots", "PE net P&L", "CE net P&L", "Risk at SL",
              "Spot max up", "Spot max down", "Spot at exit", "Cumulative gross P&L"]


def lot65(t: pd.DataFrame) -> pd.DataFrame:
    """Same trades re-scaled to a constant 65 lot (what Quantman does)."""
    s = t.copy()
    for c in ("Gross P&L", "PE P&L", "CE P&L"):
        s[c] = s[c] / s["Lot size"] * 65
    return s


def recon_row(name: str, t: pd.DataFrame, label: str) -> dict:
    s = R.summary(t, "Gross P&L")
    q = QUANTMAN[name]
    out = {"Run": name, "Source": label}
    for k in ("Net profit", "Trades", "Wins:Losses", "Win %", "Gross profit", "Gross loss", "Profit factor", "Max drawdown"):
        out[k] = s[k]
    out["Net vs Quantman %"] = round(100 * (s["Net profit"] / q["Net profit"] - 1), 1)
    return out


def period(t: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    d = pd.to_datetime(t["Date"])
    return t[(d >= a) & (d <= b)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key.path=value")
    ap.add_argument("--roll", action="store_true", help="also run expiry_day_rule=roll (needs WEEK2 expiry-day data)")
    ap.add_argument("--out", default="quantman_st_rsi_r1")
    a = ap.parse_args()
    t0 = time.time()
    cfg = load_config(a.set)
    out = D.reports_dir(cfg) / a.out
    out.mkdir(parents=True, exist_ok=True)
    m = E.prepare(cfg)
    print(f"prepared {len(m.days)} days in {time.time() - t0:.0f}s", flush=True)

    # ---------------- base run (copy-9 lots from config) + copy-8
    base = E.run(cfg, m)
    base = A.add_features(base, m)
    base["Result (gross)"] = base["Result"]
    base["Result"] = np.where(base["Net P&L"] > 0, "Win", "Loss")
    base["Comment"] = base.apply(A.comment, axis=1)
    print(f"base run {len(base)} trades, {time.time() - t0:.0f}s", flush=True)
    cfg8 = load_config(a.set + ["legs.pe.lots=1", "legs.ce.lots=1", f'period.start="{QUANTMAN["copy-8"]["start"]}"'])
    m8 = dataclasses.replace(m, days=[d for d in m.days if d >= pd.Timestamp(QUANTMAN["copy-8"]["start"])])
    c8 = E.run(cfg8, m8)
    print(f"copy-8 run {len(c8)} trades, {time.time() - t0:.0f}s", flush=True)

    # ---------------- reconciliation (gross, zero slippage)
    rec = pd.DataFrame([{"Run": n, "Source": "Quantman", **{k: q[k] for k in q if k not in ("start", "lots")},
                         "Net vs Quantman %": 0.0} for n, q in QUANTMAN.items()]
                       + [recon_row("copy-9", lot65(base), "ours, constant lot 65 (Quantman's method)"),
                          recon_row("copy-9", base, "ours, historical lot"),
                          recon_row("copy-8", lot65(c8), "ours, constant lot 65 (Quantman's method)"),
                          recon_row("copy-8", c8, "ours, historical lot")])
    y = lot65(base).assign(year=pd.to_datetime(base["Date"]).dt.year).groupby("year")["Gross P&L"]
    rec_y = pd.DataFrame({"Year": list(Q9_YEARS), "Quantman gross profit": [v[0] for v in Q9_YEARS.values()],
                          "Ours gross profit (lot 65)": [round(y.get_group(k).clip(lower=0).sum()) for k in Q9_YEARS],
                          "Quantman gross loss": [v[1] for v in Q9_YEARS.values()],
                          "Ours gross loss (lot 65)": [round(-y.get_group(k).clip(upper=0).sum()) for k in Q9_YEARS],
                          "Ours trades": [len(y.get_group(k)) for k in Q9_YEARS]})
    rec_y["Profit gap %"] = (100 * (rec_y["Ours gross profit (lot 65)"] / rec_y["Quantman gross profit"] - 1)).round(1)
    rec_y["Loss gap %"] = (100 * (rec_y["Ours gross loss (lot 65)"] / rec_y["Quantman gross loss"] - 1)).round(1)
    smp = []
    c8s = c8.assign(D=c8["Date"].astype(str))
    for d, ti, to, pnl in SAMPLES:
        r = c8s[c8s["D"] == d]
        r = r.iloc[0] if len(r) else None
        smp.append({"Date": d, "Quantman entry": ti, "Quantman exit": to, "Quantman P&L": pnl,
                    "Ours entry": None if r is None else r["Entry time"], "Ours exit": None if r is None else r["Exit time(s)"],
                    "Ours exit reason": None if r is None else r["Exit reason"],
                    "Ours P&L (lot 65)": None if r is None else r["Gross P&L"],
                    "Gap %": None if r is None else round(100 * (r["Gross P&L"] / pnl - 1), 1)})
    smp = pd.DataFrame(smp)

    # ---------------- summary + breakdowns (net, historical lots)
    summ = pd.DataFrame({"Metric": list(R.summary(base, "Net P&L")),
                         "Net (costs + slippage)": list(R.summary(base, "Net P&L").values()),
                         "Gross": list(R.summary(base, "Gross P&L").values())})
    t = base.assign(Year=pd.to_datetime(base["Date"]).dt.year, Month=pd.to_datetime(base["Date"]).dt.month,
                    WeekdayN=pd.to_datetime(base["Date"]).dt.dayofweek)
    by_year = R.breakdown(t, "Year")
    by_month = R.breakdown(t, "Month")
    by_ym = R.breakdown(t.assign(YM=pd.to_datetime(t["Date"]).dt.strftime("%Y-%m")), "YM")
    by_wd = R.breakdown(t, ["WeekdayN", "Weekday"]).drop(columns="WeekdayN")
    by_dte = R.breakdown(t.assign(DTEb=t["DTE"].clip(upper=6)), "DTEb").rename(columns={"DTEb": "DTE (6 = 6+)"})
    by_exit = R.breakdown(t, "Exit reason")
    legs = R.leg_breakdown(base)
    R.equity_png(base, out / "equity.png", "NIFTY ST(10,2)+RSI70+R1, short 2 PE / long 4 CE (copy-9), historical lots")

    # ---------------- whipsaw study + filters (net P&L)
    periods = {"IS": cfg["analysis"]["in_sample"], "OOS": cfg["analysis"]["out_sample"]}
    dur = A.duration_table(base)
    wf = A.whipsaw_features(base, periods)
    scr = A.screen(base, cfg)
    ftab, is_acc = scr["table"], scr["is_accepted"]
    chosen = scr["best_pair"] or scr["top"][:1]
    print(f"filters: {len(is_acc)} accepted in-sample, chosen: {[f.name for f in chosen]}  {time.time() - t0:.0f}s", flush=True)
    filt_runs = {}
    if chosen:
        ft = E.run(cfg, m, A.predicate(chosen))
        filt_runs["Filtered re-run"] = ft
    else:
        ft = base.iloc[0:0]
    # also show the best IS single re-run even when it failed OOS (transparency)
    if is_acc and (not chosen or chosen != [is_acc[0]]):
        filt_runs[f"IS-best single ({is_acc[0].name})"] = E.run(cfg, m, A.predicate([is_acc[0]]))
    cmp_rows = []
    for lab, tt in {"Base": base, **filt_runs}.items():
        for p, (lo, hi) in {"ALL": (cfg["period"]["start"], cfg["period"]["end"]), **periods}.items():
            s = R.summary(period(tt, lo, hi), "Net P&L")
            cmp_rows.append({"Run": lab, "Period": p, **{k: s[k] for k in ("Net profit", "Trades", "Win %", "Profit factor",
                                                                              "Max drawdown", "Avg loss")}})
    cmp = pd.DataFrame(cmp_rows)
    ver = A.verdict(cfg, m, base, ft, chosen, is_acc)

    roll_cmp = None
    if a.roll:
        cfg_r = load_config(a.set + ["legs.expiry_day_rule=roll"])
        rr = E.run(cfg_r, m)
        roll_cmp = pd.DataFrame([{"Expiry-day rule": lab, **{k: R.summary(tt, "Net P&L")[k] for k in
                                  ("Net profit", "Trades", "Win %", "Profit factor", "Max drawdown")},
                                  "Expiry-day trades net": round(tt.loc[tt["DTE"] == 0, "Net P&L"].sum()) if lab == "same_day"
                                  else round(tt.loc[pd.to_datetime(tt["Date"]).isin(m.cal[m.cal.index == m.cal.values].index), "Net P&L"].sum())}
                                 for lab, tt in (("same_day", base), ("roll", rr))])
        rr.to_csv(out / "trades_roll.csv", index=False)

    # ---------------- write
    trades = base[[c for c in TRADE_COLS if c in base]].rename(columns={"Spot dist above R1 (%)": "Spot distance above R1 (%)",
                                                                       "Spot dist above ST (%)": "Spot distance above SuperTrend (%)"})
    feats = base[[c for c in base if c.startswith("f_")]]
    trades.to_csv(out / "trades.csv", index=False)
    pd.concat([trades, feats], axis=1).to_csv(out / "trades_with_features.csv", index=False)
    c8.drop(columns="_sig_ts").to_csv(out / "trades_copy8.csv", index=False)
    if len(ft):
        ft.drop(columns="_sig_ts").to_csv(out / "trades_filtered.csv", index=False)
    for name, df in {"summary": summ, "reconciliation": rec, "reconciliation_by_year": rec_y, "reconciliation_samples": smp,
                     "breakdown_year": by_year, "breakdown_month": by_month, "breakdown_year_month": by_ym,
                     "breakdown_weekday": by_wd, "breakdown_dte": by_dte, "breakdown_exit_reason": by_exit, "breakdown_leg": legs,
                     "whipsaw_duration": dur, "whipsaw_features": wf, "filters": ftab, "filter_comparison": cmp,
                     "verdict": ver}.items():
        df.to_csv(out / f"{name}.csv", index=False)
    if roll_cmp is not None:
        roll_cmp.to_csv(out / "expiry_day_rule.csv", index=False)
    gaps = m.gaps.frame()
    missing = [d for d in m.days if D.option_day(cfg, d).empty]
    gaps = pd.concat([gaps, pd.DataFrame({"date": [d.date() for d in missing], "what": "no_option_data_WEEK1",
                                          "detail": "day has no cached option panel"})]).drop_duplicates(["date", "what"])
    gaps.sort_values("date").to_csv(out / "data_gaps.csv", index=False)
    if filt_runs:
        R.equity_png(base, out / "equity_filtered.png", "Base vs filtered (net)", {k: v for k, v in filt_runs.items()})

    sections = [
        ("Setup", "NIFTY spot 3-min (from 1-min, 09:15-aligned, continuous indicators). Entry: Close > SuperTrend(10,2) AND "
                  "RSI(14) > 70 AND Close > daily pivot R1 (previous session's 1-min H/L/last close). Fill at the next 1-min open. "
                  f"Legs: SELL {cfg['legs']['pe']['lots']} lot PE + BUY {cfg['legs']['ce']['lots']} lot CE, current-week, premium nearest "
                  f"Rs {cfg['legs']['target_premium']}; per-leg SL 25% on 1-min high/low. Exit: 3-min Close < SuperTrend or 15:14. "
                  f"Max 1 trade/day. Period {cfg['period']['start']} to {cfg['period']['end']}. Net = brokerage, STT, exchange, SEBI, "
                  f"stamp, GST at dated rates + {cfg['costs']['slippage_pts']} pt slippage per leg per fill. Historical lot sizes."),
        ("1. Reconciliation with Quantman (gross, zero slippage)", rec), ("copy-9 by year", rec_y),
        ("copy-8 sample trades", smp),
        ("2. Summary, copy-9, historical lots", summ), ("Equity", out / "equity.png"),
        ("By year", by_year), ("By month", by_month), ("By weekday", by_wd), ("By DTE", by_dte),
        ("By exit reason", by_exit), ("By leg", legs),
        ("3. Whipsaws: P&L by trade duration", dur),
        ("Entry-time features: quick (<60 min) vs held trades; AUC > 0.5 = higher value -> more likely quick / loss", wf),
        ("4. Filters accepted in-sample (2021-23), checked out-of-sample (2024-26)", ftab if len(ftab) else "No filter passed the in-sample acceptance rule."),
        ("Chosen filters", ", ".join(f.name for f in chosen) if chosen else "None: no in-sample choice also improved 2024-26."),
        ("Base vs filtered re-run (later same-day signals taken)", cmp),
    ]
    if filt_runs:
        sections.append(("Equity, base vs filtered", out / "equity_filtered.png"))
    if roll_cmp is not None:
        sections.append(("Expiry-day contract rule", roll_cmp))
    sections += [("5. Verdict per losing trade", ver), ("Data gaps", gaps), ("All trades", trades)]
    R.to_html(sections, out / "report.html", "Quantman replica: NIFTY SuperTrend + RSI70 + R1, short PE / long CE")
    R.to_html([("Trades", trades)], out / "trades.html", "Transaction order details")
    print(rec.to_string(index=False))
    print(cmp.to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
