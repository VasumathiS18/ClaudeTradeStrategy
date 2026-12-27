import re

import numpy as np
import pandas as pd
import pytest

from strategy_lab.alphas101 import ops
from strategy_lab.alphas101.backtest import bar_returns, bh_qvalues, positions, shift_pvalue, trades
from strategy_lab.alphas101.formulas import ALPHAS, Alphas


@pytest.fixture(scope="module")
def bars():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2012-01-02", periods=2600, name="date")
    close = 5000 * np.exp(np.cumsum(rng.normal(0.0004, 0.011, len(idx))))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.004, len(idx)))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.0005, 0.01, len(idx)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.0005, 0.01, len(idx)))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.lognormal(18, 0.4, len(idx))}, index=idx)


@pytest.mark.parametrize("n", ALPHAS)
def test_every_formula_has_values_and_never_looks_ahead(bars, n):
    full = Alphas(bars, 126).compute(n)
    assert full.iloc[-500:].notna().mean() > 0.95
    assert full.iloc[-500:].nunique() > 1
    cut = 2300
    part = Alphas(bars.iloc[:cut], 126).compute(n)
    a, b = full.iloc[cut - 50:cut], part.iloc[-50:]
    pd.testing.assert_series_equal(a, b, rtol=1e-6, atol=1e-9)


def test_operators_match_plain_definitions(bars):
    x, y = bars["close"], bars["volume"]
    w, z = x.to_numpy()[-7:], y.to_numpy()[-7:]
    assert ops.correlation(x, y, 7.9).iloc[-1] == pytest.approx(np.corrcoef(w, z)[0, 1])
    assert ops.covariance(x, y, 7).iloc[-1] == pytest.approx(np.cov(w, z)[0, 1])
    assert ops.stddev(x, 7).iloc[-1] == pytest.approx(w.std(ddof=1))
    assert ops.decay_linear(x, 7).iloc[-1] == pytest.approx((w * np.arange(1, 8)).sum() / 28)
    assert ops.ts_argmax(x, 7).iloc[-1] == w.argmax() + 1
    assert ops.ts_argmin(x, 7).iloc[-1] == w.argmin() + 1
    assert ops.ts_rank(x, 7).iloc[-1] == pytest.approx((w <= w[-1]).mean())
    assert ops.delta(x, 1.9).iloc[-1] == pytest.approx(w[-1] - w[-2])
    assert ops.correlation(x * 0 + 1, y, 7).iloc[-1] == 0


def test_volume_formulas_refuse_bars_without_volume(bars):
    a = Alphas(bars.drop(columns="volume"), 126)
    with pytest.raises(KeyError):
        a.compute(12)
    assert a.compute(101).notna().any()


def test_trades_and_costs_by_hand():
    o, c = np.array([100.0, 110, 121, 121, 110]), np.array([110.0, 121, 121, 110, 110])
    pos = positions(np.array([1, 1, -1, 0, 0]), 1)          # held over bars 1,2 long and 3 short
    assert pos.tolist() == [0, 1, 1, -1, 0]
    t = trades(pos, bar_returns(o, c, 1), 1, 0.001)
    assert t["side"].tolist() == [1, -1]
    assert t["gross"].tolist() == pytest.approx([121 / 110 - 1, 1 - 110 / 121])
    assert t["net"].tolist() == pytest.approx([0.1 - 0.001, 1 - 110 / 121 - 0.001])


def test_intraday_positions_close_each_day():
    pos = positions(np.ones(6, int), 3)
    assert pos.tolist() == [0, 1, 1, 0, 1, 1]
    o, c = np.array([10.0, 10, 20, 50, 50, 50]), np.array([10.0, 20, 30, 50, 50, 55])
    t = trades(pos, bar_returns(o, c, 3), 3, 0)
    assert t["gross"].tolist() == pytest.approx([2.0, 0.1])   # 10 -> 30, then 50 -> 55; no overnight gap


def test_shift_pvalue_separates_foresight_from_noise():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 1500)
    assert shift_pvalue(np.sign(r).astype(np.int8), r, 1) < 0.002
    noise = [shift_pvalue(rng.choice([-1, 1], 1500).astype(np.int8), r, 1) for _ in range(200)]
    assert 0.4 < np.mean(noise) < 0.6
    assert bh_qvalues([0.01, 0.02, 0.9]).tolist() == pytest.approx([0.03, 0.03, 0.9])


def test_no_formula_was_left_out():
    methods = {int(m[1:]) for m in dir(Alphas) if re.fullmatch(r"a\d+", m)}
    assert methods == set(range(1, 102))
