from datetime import date

import numpy as np
import pandas as pd

from strategy_lab.analytics.options_edge import simulate
from strategy_lab.data.expiry import expiry_calendar
from strategy_lab.data.options_fetch import windows
from strategy_lab.indicators.options import bs_greeks, buildup, max_pain


def test_put_call_parity_and_delta():
    g = bs_greeks([22000, 22000], [22100, 22100], [5 / 365] * 2, [15, 15], [True, False], r=0.065)
    c, p = g["bs_price"]
    assert abs((c - p) - (22000 - 22100 * np.exp(-0.065 * 5 / 365))) < 1e-6
    assert 0 < g["delta"][0] < 1 and -1 < g["delta"][1] < 0
    assert abs(g["delta"][0] - g["delta"][1] - 1) < 1e-9
    assert (g["theta_day"] < 0).all() and (g["gamma"] > 0).all()


def test_zero_iv_is_nan():
    g = bs_greeks([100], [100], [0.01], [0], [True])
    assert np.isnan(g["delta"][0])


def test_max_pain_simple():
    k = np.array([100.0, 110.0, 120.0])
    # all OI at 110 (calls and puts): pain = 2000*|K-110|, minimised at 110
    assert max_pain(k, np.array([0, 1000, 0]), np.array([0, 1000, 0])) == 110.0
    # heavy put OI at 120 pulls max pain up to 120 (puts expire worthless there)
    assert max_pain(k, np.array([0, 0, 0]), np.array([0, 0, 1000])) == 120.0


def test_buildup_labels():
    b = buildup(pd.Series([1, 1, -1, -1]), pd.Series([1, -1, 1, -1]))
    assert list(b) == ["LONG_BUILDUP", "SHORT_COVERING", "SHORT_BUILDUP", "LONG_UNWINDING"]


def test_expiry_holiday_shift_and_weekday_switch():
    days = pd.bdate_range("2025-08-18", "2025-09-12")
    days = days[days != pd.Timestamp("2025-08-28")]          # pretend Thursday 28th is a holiday
    cal = expiry_calendar(days)
    assert cal[pd.Timestamp("2025-08-25")] == pd.Timestamp("2025-08-27")  # moved to Wednesday
    assert cal[pd.Timestamp("2025-08-29")] == pd.Timestamp("2025-09-02")  # first Tuesday expiry
    assert cal[pd.Timestamp("2025-09-03")] == pd.Timestamp("2025-09-09")


def test_window_pairing():
    d = [date(2025, 3, 3), date(2025, 3, 4), date(2025, 3, 5), date(2025, 3, 7), date(2025, 3, 10)]
    assert windows(d) == [(d[0], d[1]), (d[2], d[2]), (d[3], d[3]), (d[4], d[4])]


def _bars(rows):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"])


def test_same_bar_target_and_stop_counts_as_stop():
    b = _bars([[100, 101, 99, 100], [100, 125, 75, 100], [100, 100, 100, 100]])
    r = simulate(b, 0, 2)
    assert r["R_1to1"] == -1.0 and r["R_hold"] == -1.0


def test_gap_through_stop_fills_at_open():
    b = _bars([[100, 101, 99, 100], [70, 72, 69, 70], [70, 70, 70, 70]])
    r = simulate(b, 0, 2)
    assert r["R_hold"] == (70 - 100) / 20


def test_target_then_time_exit():
    b = _bars([[100, 121, 99, 118], [118, 130, 110, 125], [126, 126, 126, 126]])
    r = simulate(b, 0, 2)
    assert r["R_1to1"] == 1.0 and r["R_hold"] == (126 - 100) / 20


def test_cluster_t_sign_matches_edge():
    from strategy_lab.analytics.options_edge import _cluster_t
    rng = np.random.default_rng(1)
    days = pd.Series(np.repeat(np.arange(40), 5))
    x = pd.Series(rng.normal(0.3, 1, 200))
    assert _cluster_t(x, days, 0.0) > 0
    assert _cluster_t(-x, days, 0.0) < 0


def test_expiry_skips_special_sessions_and_extends_past_data():
    # Diwali 2021: Thu 2021-11-04 was a Muhurat-only session -> expiry Wed 11-03
    days = pd.bdate_range("2021-11-01", "2021-11-12")
    cal = expiry_calendar(days)
    assert cal[pd.Timestamp("2021-11-01")] == pd.Timestamp("2021-11-03")
    assert pd.Timestamp("2021-11-04") not in cal.index
    # last cached day is a Monday: its expiry is the next (uncached) Tuesday
    cal2 = expiry_calendar(pd.bdate_range("2026-12-07", "2026-12-14"))
    assert cal2[pd.Timestamp("2026-12-14")] == pd.Timestamp("2026-12-15")
