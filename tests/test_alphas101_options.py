import numpy as np
import pandas as pd
import pytest

from strategy_lab.alphas101.options import (
    MINUTES, charges, day_outcomes, day_panels, entries, join_days, minute_of, pick, trade_stats,
)
from strategy_lab.engine.options_intraday import costs

CHG = {"brokerage_per_order": 20, "stt_sell_pct": 0.0015, "exchange_txn_pct": 0.0003503, "sebi_pct": 1e-6,
       "stamp_buy_pct": 3e-5, "gst_pct": 0.18}
SYM = {"step": 50, "lot": 65, "slippage": 0.5}
CFG = {"exit_time": "15:15", "strike_itm": 1, "stop": 0.2, "targets": {"T20": 0.2, "HOLD": None},
       "capital_per_trade": 25000, "charges": CHG}
DAY = pd.Timestamp("2024-01-02")


def panel(path, spot=None, drop=()):
    """One contract grid (24900..25100) whose premium follows `path` at every strike."""
    spot = np.full(MINUTES, 25000.0) if spot is None else spot
    ts = DAY + pd.Timedelta("9h15min") + pd.to_timedelta(np.arange(MINUTES), unit="min")
    rows = [pd.DataFrame({"ts": ts, "opt": o, "strike": k, "open": path, "high": path, "low": path, "close": path,
                          "volume": 10})[lambda d, k=k: ~d.index.isin(drop if k == 24950 else ())]
            for o in ("CE", "PE") for k in range(24900, 25101, 50)]
    (_, p), = day_panels(pd.concat(rows), {DAY: spot}, 50)
    return p, spot


def test_target_stop_and_time_exit_by_hand():
    path = np.full(MINUTES, 100.0)
    path[60:] = 125.0
    path[120:] = 70.0
    p, spot = panel(path)
    r = day_outcomes(p["CE"], "CE", spot, CFG, SYM)
    fill, qty = 100.5, 195                                              # floor(25000 / (100.5 * 65)) = 3 lots
    # bought at minute 30: +20% target (120.6) is passed by the jump, so it fills at that minute's open
    assert r["exit"][0, 30] == 60
    assert r["rupees"][0, 30] == pytest.approx((125 - fill) * qty - costs(fill, 125.0, qty, CHG))
    # no target: the fall to 70 opens below the stop (80.4), so it fills at 70 less slippage
    assert r["exit"][1, 30] == 120
    assert r["rupees"][1, 30] == pytest.approx((69.5 - fill) * qty - costs(fill, 69.5, qty, CHG))
    # bought after the fall: nothing happens until 15:15
    assert r["exit"][1, 200] == minute_of("15:15")
    assert r["net"][1, 200] < 0
    assert np.isnan(r["net"][1, minute_of("15:15"):]).all()


def test_entry_does_not_see_the_future():
    rng = np.random.default_rng(0)
    path = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, MINUTES)))
    spot = 25000 + np.cumsum(rng.normal(0, 3, MINUTES))
    a = day_outcomes(panel(path, spot)[0]["CE"], "CE", spot, CFG, SYM)
    done = a["exit"][0, 50]
    later, s2 = path.copy(), spot.copy()
    later[int(done) + 1:] *= 3
    s2[int(done) + 1:] += 10
    b = day_outcomes(panel(later, s2)[0]["CE"], "CE", s2, CFG, SYM)
    assert a["net"][0, 50] == pytest.approx(b["net"][0, 50])


def test_missing_prices_follow_the_index():
    path, spot = np.full(MINUTES, 100.0), np.full(MINUTES, 25000.0)
    spot[200:] = 25060.0
    p, _ = panel(path, spot, drop=range(200, MINUTES))
    ce = p["CE"]
    k = list(ce.strikes).index(24950)
    assert ce.modelled[k, 200:].all() and not ce.modelled[k, :200].any()
    assert ce.close[k, 300] == pytest.approx(160.0)                     # 50 of time value + 110 intrinsic


def test_charges_match_the_repository():
    assert charges(np.array([100.0]), np.array([130.0]), np.array([65]), CHG)[0] == pytest.approx(costs(100, 130, 65, CHG))


def test_entries_fire_once_when_the_state_turns_on():
    s = np.zeros(2 * 125, np.int8)
    s[[10, 11, 12, 20]] = [1, 1, -1, 1]
    s[124:127] = 1                                                      # carried over the night: no new signal
    g = entries(s, 125, 3, 0, 374)
    assert [(d, m, g[d, m]) for d, m in zip(*np.nonzero(g))] == [(0, 33, 1), (0, 39, -1), (0, 63, 1)]


def test_pick_holds_one_position_and_limits_trades():
    cand = np.zeros((1, MINUTES), np.int8)
    cand[0, [20, 25, 31, 50, 60, 70]] = [1, 1, -1, 1, 1, 1]
    ex = np.full((1, MINUTES), np.nan)
    ex[0, [20, 25, 31, 50, 60, 70]] = [30, 40, 35, 55, 65, 75]
    assert pick(cand, ex, ex, 3).tolist() == [[0, 20, 1], [0, 31, -1], [0, 50, 1]]


def test_joined_chart_keeps_only_real_overnight_moves():
    a, b = np.full((5, MINUTES), 100.0), np.full((5, MINUTES), 40.0)
    j = join_days([a, b], np.array([0, np.log(1.1)]))
    assert j[3, MINUTES - 1] == 100 and j[0, MINUTES] == pytest.approx(110)
    assert j[4, MINUTES] == 40                                          # volume is not rescaled


def test_stats():
    s = trade_stats(np.array([0.1, -0.2, 0.3]), np.array([10.0, -20.0, 30.0]))
    assert s["win"] == pytest.approx(2 / 3) and s["pf"] == 2 and s["max_dd"] == 20


def test_lowest_fair_price_changes_the_exit_but_not_the_stop():
    spot = np.full(MINUTES, 25000.0)
    ts = DAY + pd.Timedelta("9h15min") + pd.to_timedelta(np.arange(MINUTES), unit="min")
    rows = pd.concat([pd.DataFrame({"ts": ts[:200], "opt": o, "strike": 24950 if o == "CE" else 25050, "volume": 1,
                                    **{f: 100.0 for f in ("open", "high", "low", "close")}}) for o in ("CE", "PE")])
    for share, last in ((1.0, 100.0), (0.0, 50.0)):                    # 50 points in the money, 50 of time value
        (_, p), = day_panels(rows, {DAY: spot}, 50, share)
        r = day_outcomes(p["CE"], "CE", spot, CFG, SYM)
        assert r["exit"][1, 30] == minute_of("15:15")                  # the missing prices trigger no stop
        assert r["rupees"][1, 30] == pytest.approx((last - 0.5 - 100.5) * 195 - costs(100.5, last - 0.5, 195, CHG))
