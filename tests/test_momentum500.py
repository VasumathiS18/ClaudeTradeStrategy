import numpy as np
import pandas as pd
import pytest

from strategy_lab.indicators.core import rsi
from strategy_lab.momentum500 import check_params, defaults, load_config
from strategy_lab.momentum500.engine import Market, charge, deepest_fall, rsi_table, screen, simulate, summary

CFG = load_config()


def params(**kw):
    p, bad = check_params(CFG, {**defaults(CFG), "from": "2021-01-01", "to": "2021-12-31", "slippage_pct": 0, "charges": "off", **kw})
    assert not bad
    return p


def market(paths: dict, start="2020-01-01", member=None, factor=None):
    """paths: name -> close per session; open = previous close."""
    close = np.column_stack(list(paths.values())).astype(float)
    dates = pd.bdate_range(start, periods=len(close))
    open_ = np.vstack([close[:1], close[:-1]])
    open_[np.isnan(close)] = np.nan
    return Market(dates, list(paths), open_, close, np.ones_like(close) if factor is None else factor,
                  np.ones(close.shape, bool) if member is None else member, {"NIFTY 50": np.linspace(100, 120, len(close))})


def wave(n=520, slope=0.003, seed=1, noise=0.01):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(slope, noise, n)))


def test_rsi_matches_single_series():
    x = wave(200)
    late = x.copy()
    late[:40] = np.nan
    got = rsi_table(np.column_stack([x, late]), 14)
    np.testing.assert_allclose(got[:, 0], rsi(pd.Series(x), 14))
    np.testing.assert_allclose(got[40:, 1], rsi(pd.Series(late[40:]), 14))


def test_weekly_rsi_uses_finished_weeks_only():
    m = market({"A": wave()})
    wed = next(i for i in range(300, 320) if m.dates[i].weekday() == 2)
    fri = wed - 3                                          # the Friday before
    assert m.rsi_at(14, wed)[0] == m.rsi_at(14, fri)[0] != m.rsi_at(14, fri - 1)[0]


def test_every_stretch_must_be_up():
    n = 400
    up = np.linspace(100, 200, n)
    dip = up.copy()
    dip[n - 50:n - 20] = np.linspace(dip[n - 51], 100, 30)  # falls between 3 months and 4 weeks ago, then jumps
    dip[n - 20:] = np.linspace(110, 400, 20)
    s = screen(market({"UP": up, "DIP": dip}), params(rsi_min=0), n - 1)
    assert s["ok"].tolist() == [True, False] and s["ret"][1] > 0


def test_no_lookahead():
    paths = {f"S{k}": wave(seed=k, noise=0.02) for k in range(20)}
    m = market(paths)
    cut = 400
    other = market({k: np.r_[v[:cut], v[cut:][::-1] * 3] for k, v in paths.items()})
    p = params(slots=5)
    a, b = simulate(m, p, CFG["charges"]), simulate(other, p, CFG["charges"])
    n = cut - a["lo"]
    np.testing.assert_allclose(a["value"][:n], b["value"][:n])
    assert len(a["log"]) >= 11


def test_only_members_are_bought():
    paths = {"IN": wave(seed=1), "OUT": wave(seed=2, slope=0.006)}
    member = np.ones((520, 2), bool)
    member[:, 1] = False
    r = simulate(market(paths, member=member), params(), CFG["charges"])
    assert {t["s"] for t in r["trades"]} == {0}


def crash(k=20, slots=12):
    """Everything rises, then falls together from March 2021."""
    turn = len(pd.bdate_range("2020-01-01", "2021-03-10"))
    return market({f"S{j}": np.r_[wave(turn, seed=j, slope=0.004), wave(520 - turn, seed=j + 50, slope=-0.006) * wave(turn, seed=j, slope=0.004)[-1] / 100]
                   for j in range(k)})


def test_at_most_two_exits_and_the_weakest_go_first():
    m = crash()
    r = simulate(m, params(rsi_min=55), CFG["charges"])
    busy = [e for e in r["log"] if len(e["weak"]) > 2]
    assert busy and all(len(e["sold"]) <= 2 for e in r["log"])
    for e in busy:
        v = m.rsi_at(14, e["i"] - 1)
        assert set(e["sold"]) == set(e["weak"][:2]) and v[e["sold"]].max() <= v[e["waiting"]].min()


def test_exit_needs_both_rsi_and_average():
    m = crash()
    for t in simulate(m, params(rsi_min=55), CFG["charges"])["trades"]:
        if t["why"] == "RULE":
            assert t["rsi_out"] < 60 and t["close_out"] < t["ma_out"]


def test_nothing_changes_when_no_exit_is_due():
    r = simulate(market({f"S{k}": wave(seed=k, slope=0.006, noise=0.004) for k in range(20)}), params(), CFG["charges"])
    assert len(r["log"][0]["bought"]) == 12 and not any(e["sold"] or e["bought"] for e in r["log"][1:])


def test_money_adds_up():
    p = params(charges="on", slippage_pct=0.2, rsi_min=55)
    r = simulate(crash(), p, CFG["charges"])
    assert r["fees"] > 0 and r["value"][-1] == pytest.approx(p["capital"] + sum(t["net"] for t in r["trades"]))
    assert all(t["spent"] <= p["capital"] / 12 * 1.5 for t in r["trades"]) and (r["value"] - r["invested"]).min() > -1e-6


def test_split_does_not_change_the_result():
    x = wave(seed=3, slope=0.005, noise=0.004)
    f = np.ones((520, 1))
    f[:350] = 0.5                                          # 1:1 bonus at session 350: traded price was twice the adjusted one before it
    a = simulate(market({"A": x}, factor=f), params(capital=1e8), CFG["charges"])
    b = simulate(market({"A": x}), params(capital=1e8), CFG["charges"])
    np.testing.assert_allclose(a["value"], b["value"], rtol=1e-4)


def test_delisted_stock_is_closed_at_its_last_price():
    x = wave(seed=3, slope=0.005, noise=0.004)
    x[400:] = np.nan
    t = simulate(market({"A": x, "B": wave(seed=4)}), params(), CFG["charges"])["trades"]
    gone = [q for q in t if q["why"] == "GONE"]
    assert len(gone) == 1 and gone[0]["out"] == x[399]


def test_stop_loss_sells_at_the_next_open():
    m = crash()
    for t in simulate(m, params(stop_pct=8, rsi_min=55), CFG["charges"])["trades"]:
        if t["why"] == "STOP":
            assert m.close[t["i_out"] - 1, t["s"]] <= t["buy"] * 0.92 and t["out"] == m.open[t["i_out"], t["s"]]
            break
    else:
        raise AssertionError("no stop was hit")


def test_charges_and_fall():
    assert charge(CFG["charges"], 100000, "buy") == pytest.approx(100 + 15 + 3.17 * 1.18)
    assert charge(CFG["charges"], 100000, "sell") == pytest.approx(100 + (3.17 + 12.5) * 1.18)
    assert deepest_fall(np.array([100, 120, 90, 130, 125.0]))[:1] == (pytest.approx(-0.25),)


def test_summary_years_compound_to_the_total():
    m = crash()
    p = params(rsi_min=55, to="2021-12-28")
    s = summary(m, simulate(m, p, CFG["charges"]), p)
    for name in ("strategy", "NIFTY 50"):
        assert np.prod([1 + y[name] for y in s["years"]]) == pytest.approx(1 + s[name]["total"])


def test_bad_parameters_are_named():
    assert "far_months" in check_params(CFG, {"far_months": 3})[1]
    assert "rsi_min" in check_params(CFG, {"rsi_min": 200})[1]
