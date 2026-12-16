"""Annotated 3-min premium chart of one opt01 trade (reversal candle, base, breakout, fill, stop, exit)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

UP, DOWN, INK, MUTED = "#2f7d5b", "#b5473a", "#1f2328", "#6b7280"
ACCENT, STOP_C, BASE_C = "#2b6cb0", "#b5473a", "#d9e2ec"


def plot_trade(day_panel: pd.DataFrame, t: pd.Series, path, stop_pct: float = 0.20, chart_min: int = 3) -> None:
    m1 = day_panel[(day_panel["opt"] == "CE") & (day_panel["strike"] == t["strike"])].set_index("ts").sort_index()
    day0 = m1.index[0].normalize() + pd.Timedelta("09:15:00")
    b = m1.resample(f"{chart_min}min", origin=day0, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    lo = t["rev_time"] - pd.Timedelta(minutes=10 * chart_min)
    hi = max(t["exit_time"], t["t_sig"]) + pd.Timedelta(minutes=6 * chart_min)
    b = b[(b.index >= lo) & (b.index <= hi)]
    x = np.arange(len(b))
    pos = {ts: i for i, ts in enumerate(b.index)}

    def xi(ts):  # bar position holding a timestamp (minute precision -> fractional within bar)
        start = ts.floor(f"{chart_min}min") if ts.floor(f"{chart_min}min") in pos else b.index[b.index <= ts][-1]
        return pos[start] + (ts - start) / pd.Timedelta(minutes=chart_min) - 0.5

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=130)
    for i, (o, h, l, c) in enumerate(b[["open", "high", "low", "close"]].to_numpy()):
        col = UP if c >= o else DOWN
        ax.vlines(i, l, h, color=col, lw=1)
        ax.add_patch(plt.Rectangle((i - 0.32, min(o, c)), 0.64, max(abs(c - o), 0.05), color=col, lw=0))

    r0, r1 = pos[t["rev_time"]], pos[t["t_sig"] - pd.Timedelta(minutes=chart_min)]
    ax.add_patch(plt.Rectangle((r0 - 0.5, t["rev_low"]), r1 - r0, t["base_high"] - t["rev_low"],
                               color=BASE_C, alpha=0.6, lw=0, zorder=0))
    ax.annotate(f"{t['pattern']}\n(reversal)", (r0, t["rev_low"]), xytext=(0, -28), textcoords="offset points",
                ha="center", fontsize=8, color=INK, arrowprops={"arrowstyle": "-", "color": MUTED})
    ax.hlines(t["base_high"], r0 - 0.5, r1 + 0.5, color=MUTED, ls="--", lw=1)
    ax.text(r0 - 0.4, t["base_high"], " base high", va="bottom", fontsize=8, color=MUTED)
    ax.annotate(f"breakout close {t['sig_close']:.2f}", (r1, t["sig_close"]), xytext=(0, 22),
                textcoords="offset points", ha="center", fontsize=8, color=INK,
                arrowprops={"arrowstyle": "->", "color": MUTED})

    fx, ex = xi(t["fill_time"]), xi(t["exit_time"])
    if pd.notna(t["limit"]):
        ax.hlines(t["limit"], r1 + 0.5, fx, color=ACCENT, ls=":", lw=1)
    stop = t["fill_px"] * (1 - stop_pct)
    ax.hlines(stop, fx, ex, color=STOP_C, ls="--", lw=1)
    ax.text(ex + 0.3, stop, f"stop {stop:.2f}", va="center", fontsize=8, color=STOP_C)
    ax.plot([fx], [t["fill_px"]], marker="^", ms=10, color=ACCENT, mec="white", mew=1.5, zorder=5)
    ax.annotate(f"buy {t['fill_px']:.2f}\n{t['fill_time']:%H:%M}", (fx, t["fill_px"]), xytext=(12, -30),
                textcoords="offset points", fontsize=8, color=INK)
    ax.plot([ex], [t["exit_px"]], marker="v", ms=10, color=INK, mec="white", mew=1.5, zorder=5)
    ax.annotate(f"exit {t['exit_px']:.2f} ({t['reason']})\n{t['exit_time']:%H:%M}", (ex, t["exit_px"]),
                xytext=(8, 10), textcoords="offset points", fontsize=8, color=INK)

    step = max(1, len(b) // 12)
    ax.set_xticks(x[::step], [f"{ts:%H:%M}" for ts in b.index[::step]], fontsize=8)
    ax.tick_params(axis="y", labelsize=8, colors=MUTED)
    ax.tick_params(axis="x", colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#d0d7de")
    ax.grid(axis="y", color="#eef1f4", lw=0.8)
    ax.set_xlim(-1, len(b) + 3)
    sign = "+" if t["net"] >= 0 else "-"
    ax.set_title(f"NIFTY {t['strike']:.0f} CE, {t['date']:%d %b %Y}  |  entry {t['entry']}, exit rule {t['exit']}  |  "
                 f"{t['qty']} qty, net {sign}Rs {abs(t['net']):,.0f} ({t['R_net']:+.2f}R)",
                 fontsize=10, color=INK, loc="left")
    ax.set_ylabel("premium (Rs)", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
