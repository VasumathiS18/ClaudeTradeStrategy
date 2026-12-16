import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def synthetic_daily() -> pd.DataFrame:
    """~3 years of business-day OHLC from a seeded random walk."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2020-01-01", periods=800, name="date")
    close = 10000 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(idx))))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, len(idx)))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, len(idx)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, len(idx)))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)
