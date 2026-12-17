"""Build report_v2.html from run_v2's CSVs plus a notes file of findings (notes.json: section -> text).

    python -m strategy_lab.quantman.report_v2 [--out quantman_st_rsi_r1/v2]
"""
import argparse
import json

import pandas as pd

from strategy_lab.quantman import data as D
from strategy_lab.quantman import load_config
from strategy_lab.quantman import report as R
from strategy_lab.quantman.run_v2 import wide

SHORT = ["Trades", "Win %", "Net Rs", "Net Pts", "PF Rs", "PF Pts", "Max DD Rs", "DD days", "Ret/MaxDD"]


def long_to_wide(df: pd.DataFrame, key: str = "Variant") -> pd.DataFrame:
    return wide(df.rename(columns={key: "Variant"}), ("Trades", "Net Rs", "Net Pts", "PF Pts", "Win %", "Max DD Rs", "DD days")) \
        .rename(columns={"Variant": key})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="quantman_st_rsi_r1/v2")
    a = ap.parse_args()
    out = D.reports_dir(load_config()) / a.out
    rd = lambda n: pd.read_csv(out / f"{n}.csv")
    notes = json.loads((out / "notes.json").read_text(encoding="utf-8")) if (out / "notes.json").exists() else {}
    n = lambda k: notes.get(k, "")

    scr = rd("exp0_filter_screen")
    keep = ["Filter", "IS rank", "IS Net change", "IS Pts Net change", "IS Pts New PF", "IS Winner Rs removed %",
            "OOS Net change", "OOS Pts Net change", "OOS Pts Base PF", "OOS Pts New PF", "ALL Net change", "ALL Pts Net change", "OOS improves"]
    scr = scr[[c for c in keep if c in scr]] if len(scr) else scr
    b = rd("expB_slippage_grid")
    b_all = b[b["Period"] == "ALL"][["Structure", "Slippage pts", "Trades", "Net Rs", "Net Pts", "PF Rs", "Max DD Rs", "Ret/MaxDD",
                                     "Median capital Rs", "P95 capital Rs", "Net Rs / P95 capital per yr %"]]
    b_live = rd("expB_live_comparison")[["Structure", "Slippage pts", "Period"] + SHORT + ["P95 capital Rs", "Net Rs / P95 capital per yr %"]]
    port = rd("portfolio")
    sections = [
        ("Summary", n("summary")),
        ("Caveats", n("caveats")),
        ("0a. Lot normalisation", n("pts")),
        ("0b. Filter screen (v2 rule: all IS passes -> OOS, ranked by OOS PF on points)", scr if len(scr) else "No single filter passed the IS rule on both Rs and points."),
        ("Re-runs of the OOS-ranked filters", long_to_wide(rd("exp0_reruns"))), ("", n("exp0")),
        ("A. Structural entry guards (bull, full re-runs)", long_to_wide(rd("expA_guards"))),
        ("A. Why re-runs differ from simple removal: the baseline trades each guard blocks, and what replaced them", rd("expA_removal_vs_rerun")),
        ("", n("expA")),
        ("B. Strike structure x slippage (ALL 2021-26)", b_all),
        ("B. Realistic live comparison: Rs 250 deep ITM at 1.5 pt vs ATM / ITM-1 at 0.5 pt", b_live), ("", n("expB")),
        ("C. Standalone bear leg (Close < ST, RSI < 30, Close < S1)", long_to_wide(rd("expC_bear"))), ("", n("expC")),
        ("D. Bull-trap SAR into long PE (triggers from baseline losing trades)", long_to_wide(rd("expD_sar"))),
        ("D. Net impact when added to the baseline bull leg", rd("expD_sar_impact")), ("", n("expD")),
        ("E. Conditional profit protection", long_to_wide(rd("expE_trailing"))),
        ("E. Are the big winners kept?", rd("expE_big_winners")), ("E. Exit mix", rd("expE_exit_mix")), ("", n("expE")),
        ("Expiry-day contract: same-day expiry (Quantman) vs roll to next week", rd("expiry_day_rule")
         if (out / "expiry_day_rule.csv").exists() else "not run"), ("", n("expiry")),
        ("Portfolio picks", rd("portfolio_picks")),
        ("Portfolio (daily P&L, historical lots)", port), ("Portfolio by year (net Rs)", rd("portfolio_by_year")),
        ("Bull vs bear correlation", rd("portfolio_correlation")), ("Equity", out / "equity_v2_portfolio.png"),
        ("", n("portfolio")),
        ("Data gaps", rd("data_gaps")),
    ]
    sections = [(h, o) for h, o in sections if not (isinstance(o, str) and o == "")]
    R.to_html(sections, out / "report_v2.html", "Quantman replica v2: filters, strikes, bear leg, SAR, profit protection")
    print(out / "report_v2.html")


if __name__ == "__main__":
    main()
