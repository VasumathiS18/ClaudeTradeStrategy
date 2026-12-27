"""Option buying on real 1-minute premiums.

`Panel`     every contract of every day as dense minute arrays
`outcomes`  the result of buying the ITM call or put at EVERY minute, for every exit rule. A strategy
            then only has to say when it buys, so thousands of rules can share one table.
`pick`      applies the trading state: one position at a time, a maximum number of trades a day.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

MINUTES = 375
SIDES = ("CE", "PE")


def minute_of(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m) - 555


@dataclass
class DayPanel:
    """One day of one option type: prices[field] is (strikes, 375)."""
    strikes: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    modelled: np.ndarray      # True where the minute had no saved price


def _fill_gaps(p: DayPanel, spot: np.ndarray, sign: int, tv_share: float = 1.0) -> None:
    """A minute with no saved price: last time value + intrinsic value now (before the first print: NaN).
    With `tv_share` 0 a target or time exit gets intrinsic value only, the lowest fair price; stops still use
    the full estimate, because a price that is only missing must not trigger one.

    Strikes leave the saved window when the index runs, which is exactly when an option moves most, so
    holding the last price would be wrong.
    """
    intrinsic = np.maximum(sign * (spot[None, :] - p.strikes[:, None]), 0.0)
    have = ~np.isnan(p.close)
    last = np.where(have, np.arange(MINUTES), -1)
    last = np.maximum.accumulate(last, axis=1)
    rows = np.arange(len(p.strikes))[:, None]
    tv = np.where(last >= 0, p.close[rows, np.maximum(last, 0)] - intrinsic[rows, np.maximum(last, 0)], np.nan)
    for name, share in (("open", tv_share), ("high", tv_share), ("low", 1.0), ("close", 1.0)):
        a = getattr(p, name)
        a[~have] = np.maximum(np.maximum(tv, 0) * share + intrinsic, 0.05)[~have]
    p.modelled = ~have
    p.volume[~have] = 0


def day_panels(rows: pd.DataFrame, spot: dict[pd.Timestamp, np.ndarray], step: int, tv_share: float = 1.0):
    """Yield (day, {"CE": DayPanel, "PE": DayPanel}) for the days that have a full index chart."""
    day = rows["ts"].to_numpy().astype("datetime64[D]")
    minute = ((rows["ts"].to_numpy() - day) / np.timedelta64(1, "m")).astype(int) - 555
    code = np.where(rows["opt"].astype(str).to_numpy() == "CE", 0, 1)
    order = np.argsort(day, kind="stable")
    days, first = np.unique(day[order], return_index=True)
    cols = {k: rows[k].to_numpy() for k in ("open", "high", "low", "close", "volume", "strike")}
    priced = np.minimum.reduce([cols[k] for k in ("open", "high", "low", "close")]) > 0
    for d, idx in zip(days, np.split(order, first[1:])):
        idx = idx[priced[idx]]
        key = pd.Timestamp(d)
        if key not in spot:
            continue
        out = {}
        for s, name in enumerate(SIDES):
            i = idx[code[idx] == s]
            if not len(i):
                break
            ks = np.arange(cols["strike"][i].min(), cols["strike"][i].max() + 1, step)
            r = ((cols["strike"][i] - ks[0]) // step).astype(int)
            grid = {k: np.full((len(ks), MINUTES), np.nan) for k in ("open", "high", "low", "close")}
            vol = np.zeros((len(ks), MINUTES))
            for k, g in grid.items():
                g[r, minute[i]] = cols[k][i]
            vol[r, minute[i]] = cols["volume"][i]
            p = DayPanel(ks, **grid, volume=vol, modelled=None)
            _fill_gaps(p, spot[key], 1 if name == "CE" else -1, tv_share)
            out[name] = p
        if len(out) == 2:
            yield key, out


def itm_strike(spot: np.ndarray, side: str, step: int, itm: int) -> np.ndarray:
    atm = np.round(spot / step) * step
    return (atm - itm * step if side == "CE" else atm + itm * step).astype(int)


def charges(buy: np.ndarray, sell: np.ndarray, qty: np.ndarray, c: dict) -> np.ndarray:
    b, s = buy * qty, sell * qty
    broker, txn, sebi = 2 * c["brokerage_per_order"], c["exchange_txn_pct"] * (b + s), c["sebi_pct"] * (b + s)
    return broker + txn + sebi + c["gst_pct"] * (broker + txn + sebi) + c["stt_sell_pct"] * s + c["stamp_buy_pct"] * b


def day_outcomes(p: DayPanel, side: str, spot_close: np.ndarray, cfg: dict, sym: dict) -> dict[str, np.ndarray]:
    """Buy at the open of minute m, for every m. Arrays are (exits, 375); NaN = no trade possible.

    The strike comes from the index close one minute earlier. The stop is checked from the entry minute,
    the target from the next one; a minute that touches both counts as a stop. Stops, gaps and time exits
    pay slippage, a target is a resting limit order and does not.
    """
    step, slip, stop = sym["step"], sym["slippage"], cfg["stop"]
    end = minute_of(cfg["exit_time"])
    m = np.arange(1, end)
    k = (itm_strike(spot_close[m - 1], side, step, cfg["strike_itm"]) - p.strikes[0]) // step
    ok = (k >= 0) & (k < len(p.strikes))
    k = np.clip(k, 0, len(p.strikes) - 1)
    ok &= ~p.modelled[k, m]
    fill = p.open[k, m] + slip
    t = np.arange(end)[None, :]
    live = t >= m[:, None]
    o, h, l = (getattr(p, f)[k][:, :end] for f in ("open", "high", "low"))
    sl = fill * (1 - stop)
    hit_s = live & (l <= sl[:, None])
    ks = np.where(hit_s.any(1), hit_s.argmax(1), end)
    n = len(m)
    r = np.arange(n)
    stop_px = np.where((ks < end) & (ks > m), np.minimum(o[r, np.minimum(ks, end - 1)], sl), sl) - slip
    time_px = p.open[k, end] - slip
    exits = list(cfg["targets"].values())
    out = {x: np.full((len(exits), MINUTES), np.nan) for x in ("net", "exit", "rupees")}
    model = np.zeros((len(exits), MINUTES), bool)
    qty = np.floor(cfg["capital_per_trade"] / np.where(fill > 0, fill * sym["lot"], np.inf)) * sym["lot"]
    ok &= qty > 0
    for e, tp in enumerate(exits):
        kt = np.full(n, end)
        tgt = np.full(n, np.inf)
        if tp is not None:
            tgt = fill * (1 + tp)
            hit_t = (t > m[:, None]) & (h >= tgt[:, None])
            kt = np.where(hit_t.any(1), hit_t.argmax(1), end)
        stopped = (ks < end) & (ks <= kt)
        won = ~stopped & (kt < end)
        x = np.where(stopped, ks, np.where(won, kt, end))
        px = np.where(stopped, stop_px, np.where(won, np.maximum(o[r, np.minimum(kt, end - 1)], tgt), time_px))
        px = np.maximum(px, 0.0)
        rupees = (px - fill) * qty - charges(fill, px, qty, cfg["charges"])
        out["net"][e, m] = np.where(ok, rupees / np.where(qty > 0, fill * qty, 1), np.nan)
        out["rupees"][e, m] = np.where(ok, rupees, np.nan)
        out["exit"][e, m] = np.where(ok, x, np.nan)
        model[e, m] = p.modelled[k, x]
    out["modelled"] = model
    return out


def option_chart(p: DayPanel, side: str, spot0: float, step: int, itm: int) -> tuple[int, np.ndarray]:
    """(strike, 5 x 375 OHLCV) of the contract that is `itm` steps in the money at the day's first minute."""
    k = int(np.clip((itm_strike(np.array([spot0]), side, step, itm)[0] - p.strikes[0]) // step, 0, len(p.strikes) - 1))
    a = np.stack([p.open[k], p.high[k], p.low[k], p.close[k], p.volume[k]])
    a[:3] = np.where(p.modelled[k], a[3], a[:3])           # signals do not depend on tv_share
    first = np.flatnonzero(~np.isnan(a[3]))
    if len(first) and first[0] > 0:                        # nothing printed yet: hold the first price
        a[:4, :first[0]] = a[0, first[0]]
    return int(p.strikes[k]), a


def join_days(charts: list[np.ndarray], gaps: np.ndarray) -> np.ndarray:
    """Chain daily charts into one series. Each day trades a new contract, so prices are rescaled to leave
    only the contract's own overnight move (`gaps`, log; 0 where the previous close is unknown).

    Every weekly contract decays, so the chained level sinks without end. It restarts at the real premium
    when it falls below 1e-40 (about twice a year), before floating point runs out."""
    scale, out, prev = 0.0, [], None
    for a, g in zip(charts, gaps):
        if prev is not None and prev < 1e-40:
            scale = 0.0
        elif prev is not None:
            scale = np.log(prev) + g - np.log(a[0, 0])
        f = np.exp(scale)
        out.append(np.vstack([a[:4] * f, a[4]]))
        prev = out[-1][3, -1]
    return np.concatenate(out, axis=1)


@njit(cache=True)
def pick(cand: np.ndarray, exit_ce: np.ndarray, exit_pe: np.ndarray, max_trades: int) -> np.ndarray:
    """cand: (days, 375) int8, +1 buy call / -1 buy put at that minute's open. Returns taken trades as
    (day, minute, side) rows. A new trade needs the last one closed at least one minute before."""
    out = []
    for d in range(cand.shape[0]):
        free, n = 0, 0
        for m in range(cand.shape[1]):
            s = cand[d, m]
            if s == 0 or m < free or n >= max_trades:
                continue
            x = exit_ce[d, m] if s > 0 else exit_pe[d, m]
            if np.isnan(x):
                continue
            out.append((d, m, s))
            free = int(x) + 1
            n += 1
    a = np.empty((len(out), 3), dtype=np.int64)
    for i in range(len(out)):
        a[i, 0], a[i, 1], a[i, 2] = out[i]
    return a


def entries(state: np.ndarray, bars_per_day: int, size: int, first: int, last: int) -> np.ndarray:
    """(days, 375) entry grid from a per-candle state (+1/0/-1): a trade is asked for only on the candle where
    the state turns on, at the open of the minute after that candle closes."""
    s = state.reshape(-1, bars_per_day)
    before = np.concatenate([np.zeros((len(s), 1), s.dtype), s[:, :-1]], axis=1)
    before[1:, 0] = s[:-1, -1]
    new = np.where(s != before, s, 0)
    out = np.zeros((len(s), MINUTES), dtype=np.int8)
    at = (np.arange(bars_per_day) + 1) * size
    keep = (at >= first) & (at <= last) & (at < MINUTES)
    out[:, at[keep]] = new[:, keep]
    return out


def trade_stats(net: np.ndarray, rupees: np.ndarray) -> dict:
    if not len(net):
        return {"trades": 0}
    eq = np.r_[0, np.cumsum(rupees)]
    loss = -rupees[rupees < 0].sum()
    sd = net.std(ddof=1) if len(net) > 1 else np.nan
    return {"trades": len(net), "win": (net > 0).mean(), "avg_pct": net.mean() * 100,
            "t": net.mean() / sd * np.sqrt(len(net)) if sd else np.nan,
            "pf": rupees[rupees > 0].sum() / loss if loss else np.inf, "rupees": rupees.sum(),
            "max_dd": (np.maximum.accumulate(eq) - eq).max()}


def merged_files(raw: Path, symbol: str) -> list[Path]:
    return sorted((raw / "options_merged").glob(f"{symbol}_*.parquet"))
