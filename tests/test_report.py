import pandas as pd

from strategy_lab.analytics.report import metrics


def test_metrics_compounding_and_drawdown():
    t = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04"]),
                      "opt": ["CE", "CE", "PE", "PE", "CE"],
                      "net": [10_000, -5_000, -5_000, 5_000, 20_000]})
    m = metrics(t, 100_000)
    # day returns +10%, -10%, +5%, +20%: fixed size -> +25%; scaled -> 1.1*0.9*1.05*1.2 - 1 = 24.74%
    assert m["Cumulative Return (%, fixed size)"] == "25.00%"
    assert m["Compounded Return (%, if size scaled)"] == "24.74%"
    assert m["Total Trading Days"] == "4" and m["Total Trades"] == "5"
    assert m["Max Drawdown (%)"] == "-9.09%"           # equity 1.10 -> 1.00
    assert m["Drawdown Start Date"] == "01-01-2024" and m["Drawdown End Date"] == "04-01-2024"
    assert m["Win Rate (%)"] == "75.00%"


def test_metrics_scaled_mode_uses_day_start_capital():
    t = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                      "fill_time": pd.to_datetime(["2024-01-01 10:00", "2024-01-02 10:00"]),
                      "opt": ["CE", "PE"], "net": [50_000, -30_000], "capital_before": [250_000, 300_000]})
    m = metrics(t, 250_000)
    assert m["Cumulative Return (%, with scaling)"] == "8.00%"     # 2.7L / 2.5L - 1
    assert m["Largest Losing Day (%)"] == "-10.00%"                 # -30k / 3L
    assert m["Max Drawdown (%)"] == "-10.00%"
