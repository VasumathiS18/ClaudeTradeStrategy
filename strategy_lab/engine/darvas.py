"""Strategy 3 - intraday Darvas box breakout on NIFTY spot 3-min, traded with the ITM-1 weekly CE or PE.

Box       On 3-min spot bars (labelled by close), the box before bar i is the longest run of
          consecutive bars j..i-1 of the same session with (max high - min low) <= tight_pct of
          the run's mid price, at least min_bars long, starting no earlier than the bar after the
          last breakout. Box top = max high, box bottom = min low of the run (wicks included).
Signal    bar i closes above the box top -> CE; closes below the box bottom -> PE. Signal time =
          bar i close (<= last_signal). After a breakout the next box must be built from bars after
          the breakout bar. A bar that pokes out but closes inside is no signal.
Volume    Spot index has no volume, so the volume check uses the traded option itself: the
          breakout bar's 3-min volume / mean 3-min volume of the same contract over the box bars
          (vol_ratio). Filter variants require vol_ratio >= k.
Contract  ITM-1 at the signal minute (CE = ATM - step, PE = ATM + step), fixed for the trade.
Trade     engine/orb.simulate: buy next 1-min open + slippage, stop fill x (1 - 20%), target
          fill x (1 + TP), stop first when one bar touches both, time exit at 15:15 open.
          One position at a time, max_trades fills a day (engine/orb.select).
"""
import numpy as np
import pandas as pd

from strategy_lab.engine.orb import simulate

ONE_MIN = pd.Timedelta(minutes=1)


def boxes(bars3: pd.DataFrame, tight_pct: float, min_bars: int, last: pd.Timestamp) -> pd.DataFrame:
    """Breakout signals of one session. bars3: 3-min spot bars labelled by close."""
    h, l, c = (bars3[k].to_numpy(float) for k in ("high", "low", "close"))
    t = bars3.index
    rows, start = [], 0
    for i in range(min_bars, len(c)):
        if t[i] > last:
            break
        j = None
        for jj in range(start, i - min_bars + 1):            # earliest start = longest tight run
            hi, lo = h[jj:i].max(), l[jj:i].min()
            if hi - lo <= tight_pct / 100 * (hi + lo) / 2:
                j = jj
                break
        if j is None:
            continue
        top, bot = h[j:i].max(), l[j:i].min()
        side = "CE" if c[i] > top else ("PE" if c[i] < bot else None)
        if side:
            rows.append({"t_sig": t[i], "opt": side, "spot": c[i], "box_top": top, "box_bot": bot,
                         "box_bars": i - j, "box_start": t[j] - pd.Timedelta(minutes=3),
                         "box_pct": (top - bot) / ((top + bot) / 2) * 100})
            start = i + 1
    return pd.DataFrame(rows)


def _vol3(c: pd.DataFrame, a: pd.Timestamp, b: pd.Timestamp) -> float:
    """Option volume between minutes a (incl.) and b (excl.)."""
    return float(c.loc[(c.index >= a) & (c.index < b), "volume"].sum())


def candidates(bars3: pd.DataFrame, panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    p, var = cfg["params"], cfg["variants"]
    date = bars3.index[0].normalize()
    at = lambda hhmm: date + pd.Timedelta(hhmm + ":00")
    exit_ts = np.datetime64(at(p["exit_time"]))
    step = float(np.median(np.diff(np.sort(panel["strike"].unique()))))
    atm = panel[(panel["offset"] == 0) & (panel["opt"] == "CE")].groupby("ts")["strike"].last().sort_index()
    series = {k: g.set_index("ts").sort_index() for k, g in panel.groupby(["opt", "strike"])}
    slip = p["slippage_pts"]
    rows = []
    for tight in var["tight_pct"]:
        sig = boxes(bars3, tight, p["min_bars"], at(p["last_signal"]))
        for n, s in sig.iterrows():
            a = atm.asof(s["t_sig"] - ONE_MIN)
            if not np.isfinite(a):
                continue
            k = a - p["strike_itm"] * step if s["opt"] == "CE" else a + p["strike_itm"] * step
            c = series.get((s["opt"], k))
            if c is None:
                continue
            ts = c.index.to_numpy()
            fi = int(np.searchsorted(ts, np.datetime64(s["t_sig"])))
            if fi >= len(ts):
                continue
            box_vol = _vol3(c, s["box_start"], s["t_sig"] - pd.Timedelta(minutes=3)) / s["box_bars"]
            brk_vol = _vol3(c, s["t_sig"] - pd.Timedelta(minutes=3), s["t_sig"])
            o, h, l = (c[x].to_numpy(float) for x in ("open", "high", "low"))
            e = o[fi] + slip
            for ex, tp in var["exits"].items():
                x = simulate(o, h, l, ts, fi, e, p["stop_pct"], tp, exit_ts, var["tp_buckets"])
                rows.append({"date": date, "tight": f"T{tight:.2f}", "exit": ex, "sig_no": n, **s.to_dict(),
                             "strike": k, "vol_ratio": brk_vol / box_vol if box_vol > 0 else np.nan,
                             "fill_time": pd.Timestamp(ts[fi]), "fill_px": e,
                             "exit_time": pd.Timestamp(ts[x["xi"]]),
                             "exit_px": x["px"] - (slip if x["market"] else 0.0),
                             "reason": x["reason"], "reach": x["reach"]})
    return pd.DataFrame(rows)
