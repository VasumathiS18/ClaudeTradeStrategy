import pandas as pd

from strategy_lab.data.resample import align_to_daily, resample


def test_weekly_bar_aggregation(synthetic_daily):
    w = resample(synthetic_daily, "W")
    wk = synthetic_daily.loc["2020-01-06":"2020-01-10"]
    row = w.loc["2020-01-10"]
    assert row["open"] == wk["open"].iloc[0]
    assert row["high"] == wk["high"].max()
    assert row["low"] == wk["low"].min()
    assert row["close"] == wk["close"].iloc[-1]
    assert row["last_date"] == pd.Timestamp("2020-01-10")


def test_last_partial_period_is_incomplete(synthetic_daily):
    d = synthetic_daily.loc[:"2020-01-15"]  # Wednesday, mid-week and mid-month
    assert not resample(d, "W")["complete"].iloc[-1]
    assert not resample(d, "M")["complete"].iloc[-1]
    assert resample(d, "W")["complete"].iloc[-2]


def test_weekly_value_visible_only_after_week_closes(synthetic_daily):
    w = resample(synthetic_daily, "W")
    al = align_to_daily(synthetic_daily.index, w, ["close"])
    # week ending Fri 2020-01-10: not visible on its own days, visible from Mon 2020-01-13
    assert al.loc["2020-01-10", "close"] != w.loc["2020-01-10", "close"]
    assert al.loc["2020-01-13", "close"] == w.loc["2020-01-10", "close"]
    assert al.loc["2020-01-17", "close"] == w.loc["2020-01-10", "close"]


def test_monthly_value_visible_from_first_day_of_next_month(synthetic_daily):
    m = resample(synthetic_daily, "M")
    al = align_to_daily(synthetic_daily.index, m, ["high"])
    jan = m.loc["2020-01-31", "high"]
    assert al.loc["2020-01-31", "high"] != jan
    assert al.loc["2020-02-03", "high"] == jan  # 2020-02-03 is the first Feb business day


def test_alignment_unchanged_by_future_data(synthetic_daily):
    full = align_to_daily(synthetic_daily.index, resample(synthetic_daily, "M"), ["close"])
    cut = synthetic_daily.loc[:"2021-06-15"]
    part = align_to_daily(cut.index, resample(cut, "M"), ["close"])
    pd.testing.assert_series_equal(full.loc[cut.index, "close"], part["close"])
