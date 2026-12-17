"""Quantman-style summary metrics, breakdowns, equity curve, CSV + HTML output."""
import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _streak(x: pd.Series, win: bool) -> int:
    best = cur = 0
    for v in (x > 0) if win else (x <= 0):
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def summary(t: pd.DataFrame, col: str = "Net P&L") -> dict:
    x = t[col].reset_index(drop=True)
    dates = pd.to_datetime(t["Date"]).reset_index(drop=True)
    eq = x.cumsum()
    peak = eq.cummax().clip(lower=0)
    dd = peak - eq
    i_trough = int(dd.idxmax()) if len(dd) else 0
    i_peak = int(eq.iloc[:i_trough + 1].idxmax()) if i_trough and eq.iloc[:i_trough + 1].max() > 0 else 0
    rec = eq.iloc[i_trough:][eq.iloc[i_trough:] >= peak.iloc[i_trough]]
    end = dates.iloc[rec.index[0]] if len(rec) else dates.iloc[-1]
    w, lo = x[x > 0], x[x <= 0]
    return {"Net profit": round(x.sum(), 2), "Trades": len(x), "Wins:Losses": f"{len(w)}:{len(lo)}",
            "Win %": round(100 * len(w) / max(len(x), 1), 2), "Avg profit": round(w.mean(), 2) if len(w) else 0,
            "Avg loss": round(lo.mean(), 2) if len(lo) else 0, "Max profit": round(x.max(), 2), "Max loss": round(x.min(), 2),
            "Gross profit": round(w.sum(), 2), "Gross loss": round(-lo.sum(), 2),
            "Profit factor": round(w.sum() / -lo.sum(), 2) if len(lo) and lo.sum() else np.nan,
            "Expectancy / trade": round(x.mean(), 2), "Max drawdown": round(dd.max(), 2),
            "Max DD from": str(dates.iloc[i_peak].date()) if len(x) else "", "Max DD trough": str(dates.iloc[i_trough].date()) if len(x) else "",
            "Max DD days (peak to recovery)": int((end - dates.iloc[i_peak]).days) if len(x) else 0,
            "Max win streak": _streak(x, True), "Max loss streak": _streak(x, False),
            "Avg risk per trade (both SLs hit)": round(t["Risk at SL"].mean(), 2) if "Risk at SL" in t else np.nan,
            "Return / max DD": round(x.sum() / dd.max(), 2) if dd.max() else np.nan}


def breakdown(t: pd.DataFrame, by, col: str = "Net P&L") -> pd.DataFrame:
    def agg(g):
        x = g[col]
        w, lo = x[x > 0].sum(), -x[x <= 0].sum()
        return pd.Series({"Trades": len(x), "Win %": round(100 * (x > 0).mean(), 1), "Gross P&L": round(g["Gross P&L"].sum()),
                          "Net P&L": round(g["Net P&L"].sum()), "Gross profit": round(w), "Gross loss": round(lo),
                          "PF": round(w / lo, 2) if lo else np.nan, "Avg": round(x.mean())})
    return t.groupby(by, sort=True).apply(agg, include_groups=False).reset_index()


def leg_breakdown(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for side, name in (("PE", "Short PE"), ("CE", "Long CE")):
        g, n = t[f"{side} P&L"], t[f"{side} net P&L"]
        rows.append({"Leg": name, "Trades": len(t), "Leg win %": round(100 * (n > 0).mean(), 1),
                     "Gross P&L": round(g.sum()), "Net P&L": round(n.sum()), "Avg net": round(n.mean()),
                     "SL hits": int((t[f"{side} exit reason"] == f"{side}_SL").sum()),
                     "Net P&L when SL hit": round(n[t[f"{side} exit reason"] == f"{side}_SL"].sum())})
    return pd.DataFrame(rows)


def equity_png(t: pd.DataFrame, path: Path, title: str, extra: dict[str, pd.DataFrame] | None = None) -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    d = pd.to_datetime(t["Date"])
    for col, lab in (("Gross P&L", "Gross"), ("Net P&L", "Net (costs + slippage)")):
        a1.plot(d, t[col].cumsum() / 1e5, label=lab)
    for lab, e in (extra or {}).items():
        a1.plot(pd.to_datetime(e["Date"]), e["Net P&L"].cumsum() / 1e5, label=lab, ls="--")
    eq = t["Net P&L"].cumsum()
    a2.fill_between(d, -(eq.cummax().clip(lower=0) - eq) / 1e5, 0, color="tab:red", alpha=.4)
    a1.set_ylabel("Cumulative P&L (Rs lakh)")
    a2.set_ylabel("Net DD (lakh)")
    a1.set_title(title)
    a1.legend()
    a1.grid(alpha=.3)
    a2.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def kv_table(d: dict) -> pd.DataFrame:
    return pd.DataFrame({"Metric": list(d), "Value": list(d.values())})


def to_html(sections: list[tuple[str, object]], path: Path, title: str) -> None:
    css = ("body{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#222}h1{font-size:22px}h2{font-size:17px;margin-top:28px;"
           "border-bottom:1px solid #ccc}table{border-collapse:collapse;font-size:12px;margin:6px 0}td,th{border:1px solid #ddd;"
           "padding:3px 6px;text-align:right}th{background:#f3f3f3;position:sticky;top:0}td:first-child{text-align:left}"
           ".wrap{max-height:640px;overflow:auto}p{max-width:1000px;line-height:1.45}")
    parts = [f"<html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{css}</style></head><body><h1>{html.escape(title)}</h1>"]
    for head, obj in sections:
        if head:
            parts.append(f"<h2>{html.escape(head)}</h2>")
        if isinstance(obj, pd.DataFrame):
            body = obj.to_html(index=False, na_rep="", float_format=lambda v: f"{v:,.2f}")
            parts.append(f"<div class='wrap'>{body}</div>" if len(obj) > 25 else body)
        elif isinstance(obj, Path):
            parts.append(f"<img src='{obj.name}' style='max-width:1100px'>")
        else:
            parts.append(f"<p>{obj}</p>")
    parts.append("</body></html>")
    path.write_text("\n".join(parts), encoding="utf-8")
