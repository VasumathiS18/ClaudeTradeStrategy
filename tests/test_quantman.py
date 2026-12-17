"""Hand-checked values for the Quantman replica's indicators and leg SL fills."""
import numpy as np
import pandas as pd
import pytest

from strategy_lab.quantman import engine as E
from strategy_lab.quantman import indicators as I
from strategy_lab.quantman import load_config
from strategy_lab.quantman.costs import leg_charges
from strategy_lab.quantman.data import Gaps, lot_size


def test_pivots_traditional():
    d = pd.DataFrame({"high": [110.0, 0], "low": [90.0, 0], "close": [100.0, 0]}, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))
    p = I.pivots(d).iloc[1]                       # uses the previous day's H/L/C
    assert (p["P"], p["R1"], p["S1"], p["R2"], p["S2"]) == (100, 110, 90, 120, 80)
    assert np.isnan(I.pivots(d).iloc[0]["R1"])


def test_rsi_wilder():
    # 14 changes: 7 x +1 and 7 x -1 -> avg gain = avg loss = 0.5 -> RSI 50
    c = [100.0]
    for k in range(14):
        c.append(c[-1] + (1 if k % 2 == 0 else -1))
    c.append(c[-1] + 2)                           # next change +2
    r = I.rsi(pd.Series(c), 14)
    assert np.isnan(r.iloc[13]) and r.iloc[14] == pytest.approx(50.0)
    ag, al = (0.5 * 13 + 2) / 14, (0.5 * 13) / 14  # Wilder update
    assert r.iloc[15] == pytest.approx(100 - 100 / (1 + ag / al))   # 56.67
    assert I.rsi(pd.Series(np.arange(20.0)), 14).iloc[-1] == 100.0


def test_supertrend_hand_example():
    df = pd.DataFrame({"high": [10, 11, 12, 13, 12.0], "low": [8, 9, 10, 11, 8.0], "close": [9, 10, 11, 12, 8.5]})
    st = I.supertrend(df, n=3, mult=1.0)
    # TR = 2,2,2,2,4 -> ATR(3) = 2, 2, (2*2+4)/3
    assert st["atr"].iloc[2:].tolist() == pytest.approx([2, 2, 8 / 3])
    # i2: up, line = lower band 11-2 = 9; i3: lower band ratchets to 10; i4: close 8.5 < 10 -> down, line = upper 10+8/3
    assert st["st_dir"].iloc[2:].tolist() == [1, 1, -1]
    assert st["st"].iloc[2:].tolist() == pytest.approx([9, 10, 10 + 8 / 3])
    assert st["st_age"].iloc[4] == 0


def test_resample_aligned_to_0915():
    idx = pd.date_range("2024-01-02 09:15", periods=6, freq="1min")
    s = pd.DataFrame({"open": [1, 2, 3, 4, 5, 6.0], "high": [2, 3, 9, 5, 6, 7.0], "low": [0.5, 1, 2, 3, 1, 5.0],
                      "close": [2, 3, 4, 5, 6, 7.0]}, index=idx)
    b = I.resample(s, 3)
    assert list(b.index.strftime("%H:%M")) == ["09:15", "09:18"]
    assert b.iloc[0][["open", "high", "low", "close"]].tolist() == [1, 9, 0.5, 4]
    assert b.iloc[1]["close_time"] == pd.Timestamp("2024-01-02 09:21")


def _opt(prices):
    """One-strike option bars from (open, high, low, close) tuples starting 10:00."""
    ts = pd.date_range("2024-01-02 10:00", periods=len(prices), freq="1min")
    return pd.DataFrame([{"ts": t, "strike": 21000.0, "open": o, "high": h, "low": l, "close": c}
                         for t, (o, h, l, c) in zip(ts, prices)])


def test_short_pe_sl_and_gap_fill():
    cfg = load_config()
    T, Tx = pd.Timestamp("2024-01-02 10:00"), pd.Timestamp("2024-01-02 10:05")
    leg = E._leg(cfg, cfg["legs"]["pe"], _opt([(200, 210, 195, 205), (205, 251, 200, 240), (240, 245, 230, 235)]), "PE", T, Tx, 21000.0, Gaps(), T)
    assert leg["entry"] == 200 and leg["why"] == "PE_SL" and leg["exit"] == pytest.approx(250)
    leg = E._leg(cfg, cfg["legs"]["pe"], _opt([(200, 210, 195, 205), (260, 270, 255, 265)]), "PE", T, Tx, 21000.0, Gaps(), T)
    assert leg["exit"] == 260                                         # opened through the SL -> fill at open


def test_long_ce_sl_and_signal_exit():
    cfg = load_config()
    T, Tx = pd.Timestamp("2024-01-02 10:00"), pd.Timestamp("2024-01-02 10:02")
    leg = E._leg(cfg, cfg["legs"]["ce"], _opt([(200, 205, 160, 170), (170, 180, 140, 150)]), "CE", T, Tx, 21000.0, Gaps(), T)
    assert leg["why"] == "CE_SL" and leg["exit"] == 150 and leg["exit_time"] == pd.Timestamp("2024-01-02 10:01")
    leg = E._leg(cfg, cfg["legs"]["ce"], _opt([(200, 205, 190, 195), (195, 210, 190, 205), (207, 210, 200, 202)]), "CE", T, Tx, 21000.0, Gaps(), T)
    assert leg["why"] is None and leg["exit"] == 207                  # no SL: exit at the 10:02 open


def test_lot_sizes_by_expiry():
    cfg = load_config()
    assert [lot_size(cfg, pd.Timestamp(d)) for d in
            ("2021-07-22", "2021-07-29", "2024-04-25", "2024-05-02", "2024-12-26", "2025-01-02", "2025-12-30", "2026-01-06")] \
        == [75, 50, 50, 25, 25, 75, 75, 65]


def test_charges_dated():
    cfg = load_config()
    c = leg_charges(cfg, "2025-01-10", 100, 110, 75)
    assert c["stt"] == pytest.approx(0.001 * 110 * 75) and c["brokerage"] == 40
    assert leg_charges(cfg, "2026-05-01", 100, 110, 75)["stt"] == pytest.approx(0.0015 * 110 * 75)


def test_pick_strike_modes():
    cfg = load_config()
    cur = pd.DataFrame({"strike": [21900.0, 21950, 22000, 22050, 22100], "open": [400, 330, 260, 200, 150.0]})
    lc = dict(cfg["legs"]["ce"])
    assert E.pick_strike(cfg, {**lc, "strike": "premium"}, cur, "CE", 22010) == 22000
    assert E.pick_strike(cfg, {**lc, "strike": "atm"}, cur, "CE", 22030) == 22050      # rounds to the nearest 50
    assert E.pick_strike(cfg, {**lc, "strike": "itm1"}, cur, "CE", 22010) == 21950
    assert E.pick_strike(cfg, {**lc, "strike": "itm1"}, cur, "PE", 22010) == 22050


def test_guards():
    cfg = load_config(["guards.active=[F1_EXHAUST, F2_MIDDAY, F3_WEEKEND, F4_GAP_RED, F5_DTE1]"])
    base = {"st_age": 10, "entry_time": "10:30", "weekday": 2, "first_red": False, "gap_pct": 0.1, "dte": 2}
    assert E.guard_blocks(cfg, base) is None
    assert E.guard_blocks(cfg, {**base, "st_age": 35}) == "F1_EXHAUST"
    assert E.guard_blocks(cfg, {**base, "entry_time": "13:00"}) == "F2_MIDDAY"
    assert E.guard_blocks(cfg, {**base, "entry_time": "11:45"}) is None
    assert E.guard_blocks(cfg, {**base, "weekday": 6}) == "F3_WEEKEND"
    assert E.guard_blocks(cfg, {**base, "entry_time": "09:18", "gap_pct": 0.6}) == "F4_GAP_RED"
    assert E.guard_blocks(cfg, {**base, "entry_time": "09:18", "first_red": True}) == "F4_GAP_RED"
    assert E.guard_blocks(cfg, {**base, "dte": 1}) == "F5_DTE1"
    bear = load_config(["strategy.direction=bear", "guards.active=[F4_GAP_RED]"])
    assert E.guard_blocks(bear, {**base, "entry_time": "09:18", "first_red": False}) == "F4_GAP_RED"
    assert E.guard_blocks(bear, {**base, "entry_time": "09:18", "first_red": True}) is None


def test_long_leg_take_profit_and_sl_priority():
    cfg = load_config()
    lc = {"side": "BUY", "lots": 4, "sl_pct": 0.25, "strike": "atm", "tp_pct": 0.375}
    T, Tx = pd.Timestamp("2024-01-02 10:00"), pd.Timestamp("2024-01-02 10:05")
    leg = E._leg(cfg, lc, _opt([(100, 110, 95, 105), (105, 140, 104, 130)]), "PE", T, Tx, 21000.0, Gaps(), T)
    assert leg["why"] == "PE_TP" and leg["exit"] == pytest.approx(137.5)
    leg = E._leg(cfg, lc, _opt([(100, 110, 95, 105), (145, 150, 140, 148)]), "PE", T, Tx, 21000.0, Gaps(), T)
    assert leg["exit"] == 145                                        # gapped above the target -> open
    leg = E._leg(cfg, lc, _opt([(100, 140, 70, 120)]), "PE", T, Tx, 21000.0, Gaps(), T)
    assert leg["why"] == "PE_SL"                                     # TP and SL in one bar -> SL first


def test_load_config_path_and_override(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text((__import__("strategy_lab.quantman", fromlist=["CONFIG"]).CONFIG).read_text())
    cfg = load_config(["legs.ce.lots=1"], path=p)
    assert cfg["legs"]["ce"]["lots"] == 1
