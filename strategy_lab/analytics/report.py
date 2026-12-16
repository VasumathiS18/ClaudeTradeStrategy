"""Standard strategy report: CE vs PE equity curve + drawdown chart and a performance-metrics table.

Input: a trades table with at least `date` (trading day), `opt` ('CE' / 'PE') and `net` (Rs after
costs). Returns are measured on a fixed account `capital` (default Rs 1,00,000):
  day return % = sum of that day's net P&L / capital x 100        (days with no trade are not
                                                                   trading days for the metrics)
  cumulative (chart)   = running sum of day returns per side (simple, non-compounded)
  drawdown (chart)     = cumulative minus its running peak, in percentage points
  cumulative (table)   = total net P&L / capital (fixed size per trade, as traded: Rs 25k a trade)
  max drawdown (table) = on the account equity capital + cumulative net P&L, peak to trough, in %
  compounded (table)   = prod(1 + r) - 1, i.e. IF trade size were scaled with the account each day
                         (shown for comparison only; it does not match fixed Rs 25k sizing)
  drawdown duration    = trading days from the peak before the trough until a new high
                         (or the last day if the equity has not recovered)
  Sharpe               = mean / std of day returns x sqrt(252)
Scaled trades (a `capital_before` column, from analytics/portfolio.scaled): day return = day's net /
capital at the start of that day; equity = the real account path; cumulative = final capital /
starting capital - 1; the chart shows each side's cumulative P&L as % of the starting capital.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CE_C, PE_C, INK, MUTED, GRID = "#3f78c4", "#d9606b", "#1f2328", "#6b7280", "#eceef1"


def daily_returns(trades: pd.DataFrame, capital: float, by_side: bool = False) -> pd.DataFrame | pd.Series:
    t = trades.assign(date=pd.to_datetime(trades["date"]).dt.normalize())
    if by_side:
        return (t.pivot_table(index="date", columns="opt", values="net", aggfunc="sum") / capital * 100)
    return t.groupby("date")["net"].sum() / capital * 100


def _streak(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def metrics(trades: pd.DataFrame, capital: float) -> dict:
    scaled = "capital_before" in trades
    if scaled:
        t = trades.sort_values("fill_time").assign(date=lambda x: pd.to_datetime(x["date"]).dt.normalize())
        day = t.groupby("date").agg(start=("capital_before", "first"), net=("net", "sum"))
        r = day["net"] / day["start"] * 100
        eq = (day["start"] + day["net"]) / capital
        comp = np.nan
        per_trade = t["net"] / t["capital_before"] * 100
    else:
        r = daily_returns(trades, capital).sort_index()
        comp = ((1 + r / 100).prod() - 1) * 100
        eq = 1 + r.cumsum() / 100                  # account equity / capital, fixed trade size
        per_trade = trades["net"] / capital * 100
    peak = eq.cummax()
    dd = eq / peak - 1
    trough = dd.idxmin()
    start = eq.loc[:trough].idxmax()
    after = eq.loc[trough:]
    rec = after[after >= peak.loc[trough]]
    end = rec.index[0] if len(rec) else r.index[-1]
    dur = int(((r.index > start) & (r.index <= end)).sum())
    cum = (eq.iloc[-1] - 1) * 100
    head = ({"Cumulative Return (%, with scaling)": f"{cum:.2f}%",
             "Final Capital (Rs)": f"{capital * eq.iloc[-1]:,.0f}"} if scaled else
            {"Cumulative Return (%, fixed size)": f"{cum:.2f}%",
             "Compounded Return (%, if size scaled)": f"{comp:.2f}%"})
    return {
        "Period": f"{r.index[0]:%d-%m-%Y} to {r.index[-1]:%d-%m-%Y}",
        **head,
        "Win Rate (%)": f"{(r > 0).mean() * 100:.2f}%",
        "Total Trading Days": f"{len(r)}",
        "Total Trades": f"{len(trades)}",
        "Avg Return per Day (%)": f"{r.mean():.2f}%",
        "Median Day Return (%)": f"{r.median():.2f}%",
        "Avg Winning Day (%)": f"{r[r > 0].mean():.2f}%",
        "Avg Losing Day (%)": f"{r[r <= 0].mean():.2f}%",
        "Max Drawdown (%)": f"{dd.min() * 100:.2f}%",
        "Drawdown Start Date": f"{start:%d-%m-%Y}",
        "Drawdown Bottom Date": f"{trough:%d-%m-%Y}",
        "Drawdown End Date": f"{end:%d-%m-%Y}" + ("" if len(rec) else " (not recovered)"),
        "Max Drawdown Duration (days)": f"{dur} (trading days)",
        "Return / Max Drawdown": f"{cum / abs(dd.min() * 100):.2f}" if dd.min() < 0 else "n/a",
        "Largest Winning Day (%)": f"{r.max():.2f}%",
        "Largest Losing Day (%)": f"{r.min():.2f}%",
        "Expectancy (% per trade)": f"{per_trade.mean():.2f}%",
        "Max Winning Streak (Days)": f"{_streak((r > 0).to_numpy())}",
        "Max Losing Streak (Days)": f"{_streak((r <= 0).to_numpy())}",
        "Sharpe Ratio (Day-Scaled)": f"{r.mean() / r.std(ddof=1) * np.sqrt(252):.2f}" if r.std() > 0 else "n/a",
        "Net P&L (Rs, after costs)": f"{trades['net'].sum():,.0f}",
        ("Starting Capital (Rs)" if scaled else "Capital Base (Rs)"): f"{capital:,.0f}",
    }


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9ced6")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)


def plot_equity(trades: pd.DataFrame, capital: float, title: str, path) -> None:
    side = daily_returns(trades, capital, by_side=True).fillna(0).sort_index()   # % of starting capital
    cum = side.cumsum()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7), dpi=130, sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.06})
    colors = {"CE": CE_C, "PE": PE_C}
    names = {"CE": "Call buys (CE)", "PE": "Put buys (PE)"}
    for opt in [o for o in ("CE", "PE") if o in cum]:
        a1.plot(cum.index, cum[opt], color=colors[opt], lw=1.6, label=names[opt])
        a1.annotate(f"{opt}: {cum[opt].iloc[-1]:.1f}%", (cum.index[-1], cum[opt].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
        dd = cum[opt] - cum[opt].cummax()
        a2.fill_between(dd.index, dd, 0, color=colors[opt], alpha=0.35, lw=0, label=f"{opt} DD")
        a2.plot(dd.index, dd, color=colors[opt], lw=0.8)
    a1.axhline(0, color="#c9ced6", lw=0.8)
    a1.set_ylabel("Cumulative return (% of capital)", fontsize=9, color=MUTED)
    a2.set_ylabel("Drawdown (% pts)", fontsize=9, color=MUTED)
    for a in (a1, a2):
        _style(a)
        a.legend(loc="upper left", fontsize=8, frameon=False)
    a2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%m/%y"))
    plt.setp(a2.get_xticklabels(), rotation=45)
    a1.set_title(title, fontsize=13, color=INK, fontweight="bold", loc="center")
    note = ("Cumulative net P&L after costs per side as % of the Rs {:,.0f} starting capital; trade size scales with capital"
            if "capital_before" in trades else
            "Day return = day's net P&L after costs / Rs {:,.0f} capital; simple (non-compounded) sum per side")
    fig.text(0.99, 0.005, note.format(capital),
             ha="right", fontsize=7, color=MUTED)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_table(m: dict, title: str, path) -> None:
    rows = [[str(i), k, v] for i, (k, v) in enumerate(m.items(), 1)]
    fig, ax = plt.subplots(figsize=(9, 0.3 * len(rows) + 0.3), dpi=130)
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=["Sr.No.", "Metric", "Value"], colWidths=[0.1, 0.48, 0.42],
                  bbox=[0, 0, 1, 1], cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.35)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#c9ced6")
        if r == 0:
            cell.set_facecolor("#f1f3f6")
            cell.set_text_props(fontweight="bold", color=INK)
        else:
            cell.set_text_props(color=INK, family="monospace" if c == 2 else None)
    ax.set_title(title, fontsize=13, color=INK, fontweight="bold")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_report(trades: pd.DataFrame, capital: float, name: str, out_dir) -> dict:
    m = metrics(trades, capital)
    plot_equity(trades, capital, f"{name}: CE vs PE Equity Curve & Drawdown", out_dir / "equity_drawdown.png")
    plot_metrics_table(m, f"{name}: Performance Metrics", out_dir / "metrics_table.png")
    pd.Series(m).to_csv(out_dir / "metrics.csv", header=["value"])
    return m
