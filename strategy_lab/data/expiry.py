"""Weekly index option expiry calendar (rolling expiryCode 1 = nearest weekly expiry).

NIFTY weekly expiry: Thursday up to 2025-08-28, Tuesday from 2025-09-02 (exchange change).
SENSEX: Thursday in 2026 (checked); earlier periods per RULES, unchecked.
If the nominal day is a holiday, expiry moves to the previous trading day.
Trading days come from the cached daily spot data, so holidays need no separate list.
Special sessions (Diwali Muhurat trading, the 2024-03-02 DR drill) appear in the daily data
but are not normal trading days: they never hold an expiry and are excluded from studies.
Days after the last cached date are assumed to be weekday trading days, so the final
days of the data still map to their real (future) expiry.
"""
from datetime import date, timedelta

import pandas as pd

SPECIAL_SESSIONS = {
    date(2020, 11, 14), date(2021, 11, 4), date(2022, 10, 24), date(2023, 11, 12),
    date(2024, 3, 2), date(2024, 11, 1), date(2025, 10, 21), date(2026, 11, 8),
}

RULES = {
    # symbol: list of (last nominal expiry date the weekday applies to, weekday Mon=0)
    "NIFTY": [(date(2025, 8, 28), 3), (date(2100, 1, 1), 1)],
    # SENSEX (BSE): Friday to 2024, Tuesday Jan-Aug 2025, Thursday from Sep 2025. Only the Thursday
    # period (2026) is checked against the option data's expiry-day straddle collapse.
    "SENSEX": [(date(2024, 12, 27), 4), (date(2025, 8, 26), 1), (date(2100, 1, 1), 3)],
}


def _next_weekday(d: date, wd: int) -> date:
    return d + timedelta(days=(wd - d.weekday()) % 7)


def nominal_expiry(d: date, symbol: str) -> date:
    for last, wd in RULES[symbol]:
        cand = _next_weekday(d, wd)
        if cand <= last:
            return cand
    raise ValueError(d)


def expiry_calendar(trading_days: pd.DatetimeIndex, symbol: str = "NIFTY") -> pd.Series:
    """Map each trading day -> its current weekly expiry date (holiday-adjusted)."""
    days = sorted(d.date() for d in trading_days if d.date() not in SPECIAL_SESSIONS)
    day_set = set(days)
    if days:  # assume plain weekdays after the last cached day are trading days
        extra = [days[-1] + timedelta(days=k) for k in range(1, 15)]
        day_set |= {d for d in extra if d.weekday() < 5}
    out = {}
    for d in days:
        probe = d
        while True:
            nom = nominal_expiry(probe, symbol)
            exp = nom
            while exp not in day_set and exp > d:
                exp -= timedelta(days=1)
            if exp >= d:
                break
            probe = nom + timedelta(days=1)  # this week's expiry already passed (holiday shift)
        out[d] = exp
    s = pd.Series(out, name="expiry")
    s.index = pd.to_datetime(s.index)
    return pd.to_datetime(s)


def validate_against_panel(cal: pd.Series, panel: pd.DataFrame) -> pd.DataFrame:
    """ATM straddle / spot at 15:25. On a real expiry day it collapses toward ~0."""
    p = panel[(panel["offset"] == 0) & (panel["ts"].dt.strftime("%H:%M") == "15:25")]
    st = p.groupby([p["ts"].dt.normalize(), "opt"])["close"].first().unstack()
    spot = p.groupby(p["ts"].dt.normalize())["spot"].first()
    df = pd.DataFrame({"straddle_pct": (st["CE"] + st["PE"]) / spot * 100})
    df["is_expiry"] = df.index.isin(cal[cal.index == cal].index)
    return df
