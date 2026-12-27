"""Walk-forward voting models that combine formulas and timeframes.

Every January the best `top_n` setups are chosen by their Sharpe ratio after costs on ALL EARLIER
years, then vote for one year. Nothing from a year is used to trade that year.
"""
import numpy as np
import pandas as pd

from strategy_lab.alphas101.backtest import bar_returns, positions, summarise, trades


def net_pnl(pos: np.ndarray, ret: np.ndarray, cost: float, bpd: int) -> np.ndarray:
    """Per-bar return after costs; half the round trip is paid on each unit of position change."""
    prev = np.r_[0, pos[:-1]].astype(float)
    if bpd > 1:
        first = np.arange(len(pos)) % bpd == 0
        prev[first] = 0
    change = np.abs(pos - prev)
    if bpd > 1:                                   # forced exit at the day's end
        last = np.arange(len(pos)) % bpd == bpd - 1
        change = change + np.where(last, np.abs(pos), 0)
    return pos * ret - change * cost / 2


def vote(signals: np.ndarray, pnl: np.ndarray, years: np.ndarray, first_year: int, top_n: int,
         either_sign: bool, inverse_pnl: np.ndarray | None = None, profitable_only: bool = True) -> np.ndarray:
    """Average signal (-1..1) of the setups chosen on earlier years; columns = setups."""
    out = np.zeros(len(signals))
    for y in range(first_year, years.max() + 1):
        past, now = years < y, years == y
        score = _sharpe(pnl[past])
        side = np.ones(signals.shape[1])
        if either_sign:
            inv = _sharpe(inverse_pnl[past])
            side = np.where(inv > score, -1.0, 1.0)
            score = np.maximum(score, inv)
        best = np.argsort(-score)[:top_n]
        best = best[score[best] > (0 if profitable_only else -np.inf)]
        if len(best):
            out[now] = (signals[np.ix_(now, best)] * side[best]).mean(axis=1)
    return out


def _sharpe(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    return np.where(sd > 0, x.mean(axis=0) / np.where(sd > 0, sd, 1), -np.inf)


def threshold(v: np.ndarray, level: float) -> np.ndarray:
    return np.where(v >= level, 1, np.where(v <= -level, -1, 0)).astype(np.int8) if level > 0 else np.sign(v).astype(np.int8)


def last_known(values: np.ndarray, known_at: pd.DatetimeIndex, at: pd.DatetimeIndex) -> np.ndarray:
    """Latest value whose date is on or before each `at` date (0 before the first)."""
    i = np.searchsorted(known_at.to_numpy(), at.to_numpy(), side="right") - 1
    return np.where(i >= 0, values[np.maximum(i, 0)], 0)


def evaluate(sig: np.ndarray, bars: pd.DataFrame, bpd: int, start: pd.Timestamp, cost: float,
             price: np.ndarray | None = None) -> dict:
    o = bars["open"].to_numpy() if price is None else price
    keep = bars.index >= start
    ret = bar_returns(o, bars["close"].to_numpy(), bpd)[keep]
    pos = positions(sig, bpd)[keep]
    yrs = (bars.index[-1] - start).days / 365.25
    return {**summarise(trades(pos, ret, bpd, cost), yrs), "time_in_market": float((pos != 0).mean())}
