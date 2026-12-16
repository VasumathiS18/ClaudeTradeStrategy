import numpy as np
import pandas as pd

from strategy_lab.engine.options_intraday import Contract, _exit, costs
from strategy_lab.indicators.candles import bullish_reversal
from strategy_lab.strategies.base_breakout import scan

P = {"stop_pct": 0.20}


def bars(rows):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"])


def test_candle_patterns():
    df = bars([
        [100, 101, 90, 91],     # red
        [90, 102, 89, 101],     # engulfing
        [100, 100.5, 90, 100],  # hammer (long lower wick, small body near top)
        [100, 101, 99, 99.5],   # nothing
    ])
    pat = bullish_reversal(df).tolist()
    assert pat[1] == "engulfing"
    assert pat[2] == "hammer"
    assert pat[3] == ""


def _pattern_day(break_low=False, breakout_at=12):
    rows = [[110 - i, 111 - i, 109 - i, 109.5 - i] for i in range(6)]       # 6 falling candles
    rows.append([104, 104.5, 98, 104])                                       # hammer at i=6, low 98
    for j in range(7, 20):
        rows.append([101, 103, 99, 101])                                     # base, high 103
    if break_low:
        rows[9] = [101, 103, 97, 101]                                        # low below 98
    rows[breakout_at] = [101, 106, 100, 105]                                 # close > base high
    return bars(rows)


def test_scan_finds_breakout_after_base():
    s = scan(_pattern_day(), base_min_bars=5, decline_lookback=5)
    assert len(s) == 1
    r = s.iloc[0]
    assert (r.rev_i, r.sig_i, r.pattern) == (6, 12, "hammer")
    assert r.base_high == 104.5 and r.rev_low == 98


def test_scan_needs_five_base_candles_and_no_new_low():
    # close above the base after only 3 base candles is not a signal (it raises the base high)
    assert scan(_pattern_day(breakout_at=10), 5, 5).empty
    assert scan(_pattern_day(break_low=True), 5, 5).empty


def test_scan_decline_rule():
    df = _pattern_day()
    df.loc[3, "low"] = 90                       # a low within the 5 candles before the hammer
    assert scan(df, 5, 5).empty
    assert len(scan(df, 5, 0)) == 1


def _contract(o, h, l, c):
    ts = pd.date_range("2025-01-01 13:00", periods=len(o), freq="1min").to_numpy()
    return Contract(ts, np.array(o, float), np.array(h, float), np.array(l, float), np.array(c, float),
                    chart=pd.DataFrame(), chand=pd.Series(dtype=float))


EXIT = np.datetime64("2025-01-01 13:10")


def test_exit_gap_through_stop_fills_at_open():
    k = _contract([100, 101, 70, 70] + [70] * 8, [101, 102, 72, 72] + [70] * 8,
                  [99, 100, 69, 69] + [70] * 8, [100, 101, 70, 70] + [70] * 8)
    x = _exit(k, 0, 100.0, "A_hold", P, EXIT)
    assert x["reason"] == "stop" and x["exit_px"] == 70 and x["xi"] == 2


def test_exit_same_bar_stop_and_target_counts_stop():
    k = _contract([100, 100] + [100] * 10, [101, 125] + [100] * 10, [99, 79] + [100] * 10, [100] * 12)
    x = _exit(k, 0, 100.0, "C_1R", P, EXIT)
    assert x["reason"] == "stop" and x["exit_px"] == 80


def test_exit_breakeven_then_trail():
    o = [100, 105, 121, 130, 125, 100, 100, 100, 100, 100, 100, 100]
    h = [101, 110, 122, 140, 126, 101, 100, 100, 100, 100, 100, 100]
    l = [99, 104, 119, 129, 111, 99, 100, 100, 100, 100, 100, 100]
    k = _contract(o, h, l, o)
    x = _exit(k, 0, 100.0, "B_be_trail", P, EXIT)
    # peak 140 by bar 3 -> from bar 4 the stop is max(100, 0.8 * 140 = 112); bar 4 low 111 hits it
    assert x["reason"] == "trail" and x["xi"] == 4 and abs(x["exit_px"] - 112) < 1e-9


def test_exit_time():
    k = _contract([100] * 12, [101] * 12, [99] * 12, [100] * 12)
    x = _exit(k, 0, 100.0, "A_hold", P, EXIT)
    assert x["reason"] == "time" and x["xi"] == 10


def test_costs_reasonable():
    chg = {"brokerage_per_order": 20, "stt_sell_pct": 0.001, "exchange_txn_pct": 0.0003503,
           "sebi_pct": 1e-6, "stamp_buy_pct": 3e-5, "gst_pct": 0.18}
    c = costs(100, 110, 195, chg)
    assert 60 < c < 110
