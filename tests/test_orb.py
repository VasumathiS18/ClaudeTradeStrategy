import numpy as np
import pandas as pd

from strategy_lab.engine.orb import box, signals, simulate

D = pd.Timestamp("2025-01-06")


def bars(rows, start="09:33"):
    idx = pd.date_range(D + pd.Timedelta(start + ":00"), periods=len(rows), freq="3min")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def test_box_uses_window_minutes_only():
    idx = pd.date_range(D + pd.Timedelta("09:15:00"), periods=20, freq="1min")
    s = pd.DataFrame({"high": np.arange(20) + 100.0, "low": np.arange(20) + 90.0}, index=idx)
    assert box(s, "09:15", "09:29") == (114.0, 90.0)


def test_breakout_rearms_only_after_close_inside():
    b = bars([[100, 103, 99, 102],     # inside
              [102, 112, 101, 111],    # close above 110 -> CE
              [111, 115, 110, 114],    # still outside: no new signal
              [114, 114, 104, 105],    # back inside -> re-arm
              [105, 106, 95, 96]])     # close below 98 -> PE
    s = signals(b, 110, 98, D + pd.Timedelta("09:30:00"), D + pd.Timedelta("14:45:00"), "BREAKOUT")
    assert s["opt"].tolist() == ["CE", "PE"]
    assert s["t_sig"].iloc[0] == D + pd.Timedelta("09:36:00")


def test_rejection_signals():
    b = bars([[105, 112, 104, 108],    # pokes above 110, closes inside -> PE
              [104, 105, 96, 100]])    # pokes below 98, closes inside -> CE
    s = signals(b, 110, 98, D + pd.Timedelta("09:30:00"), D + pd.Timedelta("14:45:00"), "REVERSAL")
    assert s["opt"].tolist() == ["PE", "CE"]
    assert s["kind"].tolist() == ["rejection_high", "rejection_low"]


def test_no_signal_after_cutoff():
    b = bars([[100, 112, 99, 111]], start="14:48")    # bar closing 14:48 > 14:45
    s = signals(b, 110, 98, D + pd.Timedelta("09:30:00"), D + pd.Timedelta("14:45:00"), "BREAKOUT")
    assert s.empty


def _path(o, h, l):
    ts = pd.date_range(D + pd.Timedelta("13:00:00"), periods=len(o), freq="1min").to_numpy()
    return np.array(o, float), np.array(h, float), np.array(l, float), ts


EXIT = np.datetime64(D + pd.Timedelta("13:10:00"))
LV = [0.3, 0.4, 0.5, 0.6]


def test_target_and_reach_bucket():
    o, h, l, ts = _path([100] * 12, [101, 131, 145, 155, 100] + [100] * 7, [99] * 12)
    x = simulate(o, h, l, ts, 0, 100.0, 0.2, 0.4, EXIT, LV)
    assert x["reason"] == "target" and x["px"] == 140 and x["xi"] == 2
    hold = simulate(o, h, l, ts, 0, 100.0, 0.2, None, EXIT, LV)
    assert hold["reason"] == "time" and hold["reach"] == 0.5       # peak 155 -> 50% bucket, not 30/40


def test_stop_first_and_gap():
    o, h, l, ts = _path([100, 100, 70] + [70] * 9, [101, 135, 72] + [70] * 9, [99, 79, 69] + [70] * 9)
    x = simulate(o, h, l, ts, 0, 100.0, 0.2, 0.3, EXIT, LV)
    assert x["reason"] == "stop" and x["px"] == 80 and x["xi"] == 1  # same bar: stop wins
