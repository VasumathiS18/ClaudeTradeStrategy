import numpy as np
import pandas as pd

from strategy_lab.config import load_settings
from strategy_lab.indicators.core import atr, rsi, wilder
from strategy_lab.regimes.classifier import classify, timeline


def test_wilder_seed_and_recursion():
    s = pd.Series([1.0, 2, 3, 4, 5])
    w = wilder(s, 3)
    assert np.isnan(w.iloc[1]) and w.iloc[2] == 2.0
    assert w.iloc[3] == (2.0 * 2 + 4) / 3


def test_rsi_extremes():
    up = pd.Series(np.arange(1, 40, dtype=float))
    assert rsi(up, 14).iloc[-1] == 100.0
    assert rsi(-up, 14).iloc[-1] < 1e-9


def test_atr_positive(synthetic_daily):
    a = atr(synthetic_daily, 14).dropna()
    assert (a > 0).all()


def test_classifier_is_causal(synthetic_daily):
    """Labels for past bars must not change when future bars are appended."""
    cfg = load_settings()["regime"]
    full = classify(synthetic_daily, cfg)
    cut = synthetic_daily.iloc[:600]
    part = classify(cut, cfg)
    cols = ["trend", "vol", "context", "regime_key"]
    pd.testing.assert_frame_equal(full.loc[cut.index, cols], part[cols])


def test_timeline_segments_cover_all_bars(synthetic_daily):
    reg = classify(synthetic_daily, load_settings()["regime"])
    valid = reg[reg["regime_key"] != "NA"]
    tl = timeline(valid)
    assert tl["bars"].sum() == len(valid)
    assert (tl["regime_key"] != tl["regime_key"].shift()).all()
