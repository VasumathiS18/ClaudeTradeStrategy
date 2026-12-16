import numpy as np
import pandas as pd

from strategy_lab.analytics.portfolio import level_of, scaled
from strategy_lab.indicators.trend import supertrend

CHG = {"brokerage_per_order": 0, "stt_sell_pct": 0, "exchange_txn_pct": 0, "sebi_pct": 0,
       "stamp_buy_pct": 0, "gst_pct": 0}


def test_levels_step_up_and_down():
    assert level_of(250_000, 50_000, 50_000) == 250_000
    assert level_of(299_999, 50_000, 50_000) == 250_000
    assert level_of(300_000, 50_000, 50_000) == 300_000
    assert level_of(245_000, 50_000, 50_000) == 200_000


def test_scaled_sizing_uses_level():
    t = pd.DataFrame({"fill_time": pd.date_range("2025-01-01 10:00", periods=3, freq="D"),
                      "fill_px": [100.0, 100.0, 100.0], "exit_px": [490.0, 100.0, 80.0]})
    s = scaled(t, CHG)
    # trade 1: deploy 25k -> 3 lots (195 qty) at 100 -> +76,050 -> capital 3,26,050 -> level 3L
    assert s["qty"].tolist()[0] == 195 and s["level"].tolist()[1] == 300_000
    assert s["qty"].tolist()[1] == 260          # 30k / (100 x 65) = 4 lots
    assert np.isclose(s["R_net"].iloc[2], -1.0)


def test_supertrend_flips_with_trend():
    up = np.linspace(100, 200, 60)
    dn = np.linspace(200, 120, 60)
    c = np.r_[up, dn]
    df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c})
    st = supertrend(df, 10, 3.0)
    assert st["st_dir"].iloc[50] == 1 and st["st_dir"].iloc[-1] == -1
    assert (st["st_line"].iloc[20:55] < df["close"].iloc[20:55]).all()
