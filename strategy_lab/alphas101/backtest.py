"""Turn an alpha into positions, and positions into trades and statistics.

A "grid" is (days, bars per day). Daily and weekly bars are a grid with one bar per row and positions
may run across rows; intraday positions are closed at the end of every day.
"""
import numpy as np
import pandas as pd


def percentile(alpha: pd.Series, window: int) -> pd.Series:
    """Where the alpha sits in its own last `window` values, 0..1 with ties centred on their middle."""
    r = alpha.rolling(window, min_periods=window // 2)
    return r.rank(pct=True) - 0.5 / r.count()


def signal(pct: pd.Series, rule: str) -> np.ndarray:
    """+1 / 0 / -1 known at the close of each bar. 'always': above/below middle; 'strong': top/bottom fifth."""
    p = pct.to_numpy()
    hi, lo = {"always": (0.5, 0.5), "strong": (0.8, 0.2)}[rule]
    return np.where(p > hi, 1, np.where(p < lo, -1, 0)).astype(np.int8)


def positions(sig: np.ndarray, bars_per_day: int) -> np.ndarray:
    """Position held over bar j is the signal of bar j-1. Intraday: flat in the first bar of the day."""
    pos = np.r_[0, sig[:-1]].astype(np.int8)
    if bars_per_day > 1:
        pos = pos.reshape(-1, bars_per_day).copy()
        pos[:, 0] = 0
        pos = pos.ravel()
    return pos


def bar_returns(open_: np.ndarray, close: np.ndarray, bars_per_day: int, fill: str = "open") -> np.ndarray:
    """Log return earned by a position held over bar j.

    fill='open':  open j -> open j+1 (the last intraday bar exits at its close)
    fill='close': close j-1 -> close j (signal and fill at the same close; a check, not tradable exactly)
    """
    if fill == "close":
        return np.r_[0.0, np.log(close[1:] / close[:-1])]
    nxt = np.r_[open_[1:], close[-1]]
    if bars_per_day > 1:
        last = np.arange(len(open_)) % bars_per_day == bars_per_day - 1
        nxt = np.where(last, close, nxt)
    return np.log(nxt / open_)


def trades(pos: np.ndarray, ret: np.ndarray, bars_per_day: int, cost: float) -> pd.DataFrame:
    """One row per unbroken run of the same non-zero position. `cost` = round trip, as a fraction."""
    cut = np.r_[True, pos[1:] != pos[:-1]]
    if bars_per_day > 1:
        cut |= np.arange(len(pos)) % bars_per_day == 0
    start = np.flatnonzero(cut)
    log_ret = np.add.reduceat(ret, start)
    side = pos[start]
    length = np.diff(np.r_[start, len(pos)])
    t = pd.DataFrame({"start": start, "bars": length, "side": side,
                      "gross": side * np.expm1(log_ret)})[side != 0].reset_index(drop=True)
    t["net"] = t["gross"] - cost
    return t


def summarise(t: pd.DataFrame, years: float) -> dict:
    if t.empty:
        return {"trades": 0}
    net, eq = t["net"].to_numpy(), t["net"].cumsum().to_numpy()
    loss = -net[net < 0].sum()
    sd = net.std(ddof=1) if len(net) > 1 else np.nan
    return {
        "trades": len(t), "win": (net > 0).mean(), "win_gross": (t["gross"] > 0).mean(),
        "avg_bps": net.mean() * 1e4, "avg_gross_bps": t["gross"].mean() * 1e4,
        "net_pct_yr": net.sum() / years * 100, "gross_pct_yr": t["gross"].sum() / years * 100,
        "pf": net[net > 0].sum() / loss if loss > 0 else np.inf,
        "max_dd_pct": (np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max() * 100,
        "sharpe": net.mean() / sd * np.sqrt(len(net) / years) if sd and sd > 0 else np.nan,
        "long_share": (t["side"] > 0).mean(), "avg_bars": t["bars"].mean(),
    }


def shift_pvalue(pos: np.ndarray, ret: np.ndarray, bars_per_day: int) -> float:
    """Share of circular day shifts of the positions that earn at least as much, before costs.

    A shift keeps the number of trades, holding times and long/short mix, and only breaks the link
    between signal and market. Costs are the same for every shift, so gross is enough. Small = better
    than chance; close to 1 = the opposite trade is better than chance.
    """
    p = pos.reshape(-1, bars_per_day).astype(float)
    r = ret.reshape(-1, bars_per_day)
    n = len(p)
    score = np.fft.irfft((np.fft.rfft(r, axis=0) * np.conj(np.fft.rfft(p, axis=0))).sum(axis=1), n=n)
    return float((score >= score[0] - 1e-12).mean())


def chance_win_rate(pos, ret, bars_per_day, cost, n: int = 200, seed: int = 0) -> tuple[float, float]:
    """Mean and 95th percentile of the net win rate over random day shifts of the same positions."""
    rng = np.random.default_rng(seed)
    days = len(pos) // bars_per_day
    wins = [(trades(np.roll(pos, k * bars_per_day), ret, bars_per_day, cost)["net"] > 0).mean()
            for k in rng.integers(20, days - 20, n)]
    return float(np.mean(wins)), float(np.quantile(wins, 0.95))


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg false discovery rate for each p-value."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty(len(p))
    out[order] = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1)
    return out
