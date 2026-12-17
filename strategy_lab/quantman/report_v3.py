"""Build report_v3_final.html from run_v3's CSVs, decisions.json and notes.json (section -> findings text).

    python -m strategy_lab.quantman.report_v3
"""
import json

import pandas as pd

from strategy_lab.quantman import data as D
from strategy_lab.quantman import load_config
from strategy_lab.quantman import report as R


def main() -> None:
    out = D.reports_dir(load_config()) / "quantman_st_rsi_r1" / "v3_final"
    rd = lambda n: pd.read_csv(out / f"{n}.csv")
    notes = json.loads((out / "notes.json").read_text(encoding="utf-8")) if (out / "notes.json").exists() else {}
    dec = json.loads((out / "decisions.json").read_text())
    n = lambda k: notes.get(k, "")
    b = rd("optB_bear_grid")
    gate_cols = [c for c in b if c.startswith("G") or c == "ALL gates"]
    b_short = b[["Variant", "IS Trades", "IS PF Pts", "OOS Trades", "OOS PF Pts", "ALL Net Rs", "ALL Net Pts", "ALL PF Pts", "ALL Max DD Rs",
                 "Min trades in a year", "OOS PF Pts @1.0pt", "Combined net Rs", "Combined Ret/MaxDD", "Combined DD days"] + gate_cols]
    s = rd("optA_structures")
    sections = [
        ("Verdict", n("verdict")),
        ("Decisions (applied in code)", pd.DataFrame({"Decision": list(dec), "Value": [json.dumps(v) if isinstance(v, (dict, list)) else v
                                                                                    for v in dec.values()]})),
        ("Caveats", n("caveats")),
        ("A1. Parameter plateau (ITM-1 synthetic; one parameter swept at a time)", rd("optA_plateau")), ("", n("a1")),
        ("A2/A3. Structure and expiry-day rule (0.5 and 1.0 pt slippage)", s), ("", n("a2")), ("", n("a3")),
        ("A4. Risk audit of the final Option A (Rs @65 = points x today's lot of 65)", rd("optA_risk_audit")),
        ("A4. Worst 5 days", rd("optA_worst5_days")), ("A4. Monthly P&L distribution (Rs @65)", rd("optA_monthly_distribution")),
        ("A4. Slippage stress", rd("optA_slippage_stress")), ("", n("a4")),
        ("B. Non-mirror long PUT grid with go/no-go gates (36 variants + SAR reference)", b_short), ("", n("b")),
        ("Portfolio (daily P&L; historical lots; 0.5 pt)", rd("portfolio_v3")), ("Portfolio by year (net Rs)", rd("portfolio_v3_by_year")),
        ("Equity", out / "equity_v3_final.png"), ("", n("portfolio")),
        ("A4. Monthly P&L", rd("optA_monthly")),
    ]
    sections = [(h, o) for h, o in sections if not (isinstance(o, str) and o == "")]
    R.to_html(sections, out / "report_v3_final.html", "Quantman replica v3: Option A live-readiness + Option B long PUT")
    print(out / "report_v3_final.html")


if __name__ == "__main__":
    main()
