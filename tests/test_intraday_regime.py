import numpy as np
import pandas as pd

from strategy_lab.regimes.intraday import BUFFER, _iv_at_delta, classify, confirm, prior_rank, to_3min


def _spot(days=40, seed=3):
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range("2024-01-01", periods=days):
        idx.extend(pd.date_range(d + pd.Timedelta("09:15:00"), d + pd.Timedelta("15:29:00"), freq="1min"))
    idx = pd.DatetimeIndex(idx)
    c = 20000 * np.exp(np.cumsum(rng.normal(0, 4e-4, len(idx))))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + rng.uniform(0, 3e-4, len(idx)))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 3e-4, len(idx)))
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)


def test_3min_bars_labelled_by_close():
    b = to_3min(_spot(days=1))
    assert b.index[0].strftime("%H:%M") == "09:18" and b.index[-1].strftime("%H:%M") == "15:30"
    assert len(b) == 125


def test_prior_rank_formula():
    x = np.array([1, 2, 3, 4, 2.5])
    r = prior_rank(x, 3)
    assert np.isnan(r[:3]).all()
    assert r[3] == 3 / 4          # 4 vs [1, 2, 3]: all <= -> 3 / (3 + 1)
    assert r[4] == 1 / 4          # 2.5 vs [2, 3, 4]: one <=


def test_iv_interpolated_at_50_delta():
    delta = np.array([[0.8, 0.6, 0.4, 0.2]])
    iv = np.array([[20.0, 16.0, 14.0, 13.0]])
    assert np.isclose(_iv_at_delta(delta, iv, 0.5)[0], 15.0)
    put_d = np.array([[-0.2, -0.4, -0.6, -0.8]])
    assert np.isclose(_iv_at_delta(put_d, iv, -0.5)[0], 15.0)
    assert np.isnan(_iv_at_delta(np.array([[0.9, 0.8, 0.7, 0.6]]), iv, 0.5)[0])


def test_two_bar_confirmation_restarts_each_session():
    s = pd.Series(["A"] * 5 + ["B"] * 5)
    raw = pd.Series(["X", "A", "B", "A", "A", "X", "B", "A", "B", "B"])
    active = pd.Series([False, True, True, True, True, False, True, True, True, True])
    c = confirm(raw.where(active, BUFFER), s, active).tolist()
    assert c == [BUFFER, "A", "A", "A", "A", BUFFER, "B", "B", "B", "B"]


def test_opening_buffer_and_no_lookahead():
    spot = to_3min(_spot(days=40))
    full = classify(spot)
    assert (full.loc[full["hhmm"].isin(["09:18", "09:21", "09:24"]), "regime_state"] == BUFFER).all()
    cut = spot.index[len(spot) - 60]                     # mid-session on the last day
    part = classify(spot[spot.index <= cut])
    cols = ["natr", "natr_rank", "adx", "ema_slope", "anchor", "vol_regime", "trend_regime", "regime_state"]
    pd.testing.assert_frame_equal(part[cols], full.loc[part.index, cols])
