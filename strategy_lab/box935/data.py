"""NIFTY market data for the box strategy, read from the cached parquet files. Prices are integer paise (1 point = 100).

Files (all under strategy_lab/data/raw of the main checkout):
  NIFTY_1min.parquet, NIFTY_daily.parquet   spot bars, and the list of exchange sessions
  options_merged/NIFTY_<year>.parquet       current weekly contract, ATM+-10 strikes, CE and PE, 1-min
Spot for every session is loaded at once; option prices are read one year at a time, when a backtest first needs them.
"""
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from strategy_lab.data.expiry import SPECIAL_SESSIONS, expiry_calendar
from strategy_lab.quantman import data as D

MINUTES = 375                   # 09:15 .. 15:29, one row per minute
POINT = 100                     # paise per point
STEP = 50                       # strike spacing in points
NEAR = 4                        # strikes kept on each side of the day's ATM range
SIDES = ("CE", "PE")
OHLC = ["open", "high", "low", "close"]
HIGH, LOW, CLOSE = 1, 2, 3


@dataclass
class Market:
    dates: list[str]                                   # full sessions that can be traded, in order
    expiry: list[str]                                  # weekly expiry of each
    spot: np.ndarray                                   # (sessions, 375, 4) paise
    rsi_days: list[tuple]                              # every session incl. short ones: (date, minutes, closes), for indicators
    left_out: dict[str, str]                           # sessions that cannot be tested: {date: reason}
    read_year: Callable[[str], dict]                   # year -> {date: (bars, est)}, see load_year
    rsi: dict = field(default_factory=dict)            # already worked out, see engine.rsi_readings and rsi_live
    _years: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def options(self, i: int) -> tuple[dict, dict]:
        """Option bars of session i: {(side, strike): (375, 4) paise, 0 = no bar} and the minutes priced by far_strikes."""
        d = self.dates[i]
        with self._lock:
            if d[:4] not in self._years:
                self._years[d[:4]] = self.read_year(d[:4])
        return self._years[d[:4]].get(d, ({}, {}))


def paise(x) -> np.ndarray:
    return np.rint(np.asarray(x, dtype=float) * POINT).astype(np.int32)


def atm(close):
    """Nearest 50-point strike (halves go up), in points."""
    return (np.asarray(close) + STEP * POINT // 2) // (STEP * POINT) * STEP


# ---------------------------------------------------------------- spot
def read_spot(cfg: dict) -> pd.DataFrame:
    """1-min bars of exchange sessions, 09:15-15:29. The daily file can lag a day, so later weekdays count as sessions."""
    s = pd.read_parquet(D.raw_dir(cfg) / f"{cfg['data']['spot_symbol']}_1min.parquet", columns=OHLC)
    s = s[s.index.second == 0].between_time("09:15", "15:29")
    listed, day = D.sessions(cfg), s.index.normalize()
    return s[day.isin(listed) | ((day > listed.max()) & (day.dayofweek < 5))]


def stuck(px: np.ndarray, until: int = 360) -> int:
    """Longest run of minutes before 15:15 in which the index did not move at all (a dead price feed)."""
    still = (px[1:until, HIGH] == px[1:until, LOW]) & (px[1:until, CLOSE] == px[:until - 1, CLOSE])
    best = run = 0
    for x in still:
        run = run + 1 if x else 0
        best = max(best, run)
    return best


def load(cfg: dict) -> Market:
    s = read_spot(cfg)
    day = s.index.normalize()
    minute, px = (s.index.hour * 60 + s.index.minute - 555).to_numpy(), paise(s[OHLC].to_numpy())
    first = pd.Timestamp(cfg["data"]["first_day"])
    cuts = np.flatnonzero(np.diff(day.asi8)) + 1
    rsi_days, dates, spot, left_out = [], [], [], {}
    for i in np.split(np.arange(len(s)), cuts):
        d, iso = day[i[0]], str(day[i[0]].date())
        rsi_days.append((iso, minute[i], px[i, CLOSE]))
        if d < first:
            continue
        grid = np.zeros((MINUTES, 4), dtype=np.int32)
        grid[minute[i]] = px[i]
        for t in np.flatnonzero(grid[:, CLOSE] == 0):      # a lost minute: the index stays at its last close
            grid[t] = grid[t - 1, CLOSE] if t else px[i[0], 0]
        if d.date() in SPECIAL_SESSIONS or len(i) < 370:
            left_out[iso] = f"special short session ({len(i)} minutes)"
        elif (n := stuck(grid)) >= 5:
            left_out[iso] = f"exchange problem: index feed stuck for {n} minutes"
        else:
            dates.append(iso)
            spot.append(grid)
    cal = expiry_calendar(pd.DatetimeIndex(day.unique()), cfg["data"]["spot_symbol"])
    at = {d: n for n, d in enumerate(dates)}
    spot = np.stack(spot)

    def read_year(y: str) -> dict:
        own = [d for d in dates if d[:4] == y]
        return load_year(D.raw_dir(cfg) / "options_merged" / f"{cfg['data']['spot_symbol']}_{y}.parquet", own,
                         spot[[at[d] for d in own]])

    return Market(dates, [str(cal[pd.Timestamp(d)].date()) for d in dates], spot, rsi_days, left_out, read_year)


# ---------------------------------------------------------------- options
def load_year(path, dates: list[str], spot: np.ndarray) -> dict:
    """{date: (bars, est)} for one year; keeps the strikes within NEAR of the day's ATM range."""
    if not path.exists():
        return {}
    p = pd.read_parquet(path, columns=["ts", "opt", "strike", *OHLC])
    stamp = p["ts"].to_numpy().astype("datetime64[m]").astype(np.int64)
    daynum, minute = stamp // 1440, stamp % 1440 - 555
    pos = np.full(daynum.max() + 2, -1)
    for n, d in enumerate(dates):
        x = int(np.datetime64(d, "D").astype(np.int64))
        if x < len(pos):
            pos[x] = n
    di, strike = pos[daynum], p["strike"].to_numpy().astype(np.int64)
    a = atm(spot[:, :, CLOSE])
    lo, hi = a.min(axis=1) - NEAR * STEP, a.max(axis=1) + NEAR * STEP
    ok = np.flatnonzero((di >= 0) & (minute >= 0) & (minute < MINUTES) & (strike >= lo[di]) & (strike <= hi[di]))
    side = (p["opt"].cat.codes.to_numpy() if isinstance(p["opt"].dtype, pd.CategoricalDtype)
            else (p["opt"] == "PE").to_numpy()).astype(np.int64)
    keys, which = np.unique((di[ok] * 2 + side[ok]) * 1_000_000 + strike[ok], return_inverse=True)
    grid, mins, px = np.zeros((len(keys), MINUTES, 4), dtype=np.int32), minute[ok], paise(p[OHLC].to_numpy()[ok])
    grid[which, mins] = px
    # Dhan lists a strike twice in a few minutes, once with a neighbour's price: keep the row closest to the minute before
    slot = which * MINUTES + mins
    order = np.argsort(slot, kind="stable")
    twice = np.unique(slot[order][1:][np.diff(slot[order]) == 0])
    for x in twice.tolist():
        n, t = divmod(x, MINUTES)
        rows = px[slot == x]
        before = grid[n, t - 1, CLOSE] if t else 0
        grid[n, t] = rows[np.argmin(np.abs(rows[:, CLOSE] - before))] if before else rows[0]
    out: dict = {d: ({}, {}) for d in dates}
    for n, key in enumerate(keys.tolist()):
        out[dates[key // 1_000_000 // 2]][0][(SIDES[key // 1_000_000 % 2], key % 1_000_000)] = grid[n]
    for n, d in enumerate(dates):
        out[d][1].update(far_strikes(spot[n], out[d][0]))
    return out


def far_strikes(spot: np.ndarray, bars: dict) -> dict:
    """On big-move days a strike can leave the stored ATM+-10 band. Price those minutes as the index value of the option
    (intrinsic) plus its last known time value, and return them as {(side, strike): minutes}. Minutes in which no strike
    at all has a bar stay empty. Fills `bars` in place."""
    out = {}
    for side in SIDES:
        rows = {k: a for (s, k), a in bars.items() if s == side}
        if not rows:
            continue
        have = np.stack([a[:, CLOSE] > 0 for a in rows.values()])
        gone = have.any(axis=0) & ~have & np.maximum.accumulate(have, axis=1)
        for (k, a), miss, seen in zip(rows.items(), gone, have):
            if not miss.any():
                continue
            kp = k * POINT
            own = np.maximum(spot - kp if side == "CE" else kp - spot[:, [0, 2, 1, 3]], 0)   # a put is highest at the index low
            last = np.maximum.accumulate(np.where(seen, np.arange(MINUTES), 0))[miss]
            extra = a[last, CLOSE] - own[last, CLOSE]
            a[miss] = np.maximum(own[miss] + extra[:, None], 5)
            out[(side, k)] = set(np.flatnonzero(miss).tolist())
    return out
