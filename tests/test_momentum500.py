import threading
from http.server import BaseHTTPRequestHandler

import numpy as np
import pandas as pd
import pytest

from strategy_lab.indicators.core import rsi
from strategy_lab.momentum500 import check_params, defaults, load_config
from strategy_lab.momentum500.data import exact_factor, load, rights_factor
from strategy_lab.momentum500.report import fresh_start, run_payload
from strategy_lab.momentum500.serve import VERSION, Handler, Server, same_version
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


def test_buys_of_one_month_share_the_cash_equally():
    turns = np.repeat(np.random.default_rng(3).normal(0, .003, (10, 40)), 52, 0)                  # trends that come and go
    m = market({f"S{k}": wave(seed=k, slope=turns[:, k] + .0005) for k in range(40)})
    r = simulate(m, params(rsi_min=55), CFG["charges"])
    spent = {(t["s"], t["i_in"]): t["spent"] for t in r["trades"]}
    later = [[spent[s, e["i"]] for s in e["bought"]] for e in r["log"][1:] if len(e["bought"]) > 1]
    assert later and all(min(x) > 0.9 * max(x) for x in later)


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


@pytest.mark.parametrize("add", ["up", "down", "both"])
def test_extra_buys_follow_the_rule(add):
    m = market({f"S{k}": wave(seed=k, slope=0.002, noise=0.025) for k in range(40)})
    p = params(add=add, rsi_min=50, rsi_exit=40, charges="on", slippage_pct=0.2)
    r = simulate(m, p, CFG["charges"])
    signs = set()
    for t in r["trades"]:
        assert len(t["buys"]) <= 3 and t["spent"] == pytest.approx(sum(b["spent"] for b in t["buys"]))
        assert t["buy"] == pytest.approx(sum(b["px"] * b["qty"] for b in t["buys"]) / sum(b["qty"] for b in t["buys"]))
        for a, b in zip(t["buys"], t["buys"][1:]):
            move = m.last[b["i"] - 1, t["s"]] / a["px"] - 1
            assert abs(move) >= 0.1 and b["i"] in [e["i"] for e in r["log"]] and b["px"] == pytest.approx(m.open[b["i"], t["s"]] * 1.002)
            signs.add(np.sign(move))
    assert signs == {"up": {1}, "down": {-1}, "both": {1, -1}}[add]
    for e in r["log"]:
        assert not set(e["added"]) & (set(e["weak"]) | set(e["bought"]) | set(e["sold"]))
    assert r["value"][-1] == pytest.approx(p["capital"] + sum(t["net"] for t in r["trades"])) and (r["value"] - r["invested"]).min() > -1e-6
    assert all(x["spent"] <= p["capital"] / 24 for t in r["trades"] for x in t["buys"][:1] if x["i"] == r["lo"])


def test_details_do_nothing_while_buying_more_is_off():
    m = crash()
    a, b = (simulate(m, params(rsi_min=55, **kw), CFG["charges"]) for kw in ({}, {"first_pct": 20, "add_step": 1, "add_max": 9}))
    np.testing.assert_array_equal(a["value"], b["value"])
    assert all(len(t["buys"]) == 1 for t in a["trades"])


def test_no_extra_buy_after_leaving_the_index():
    x = {f"S{k}": wave(seed=k, slope=0.006, noise=0.004) for k in range(4)}
    member = np.ones((520, 4), bool)
    member[300:, 0] = False
    t = {q["s"]: q for q in simulate(market(x, member=member), params(add="up", add_max=20), CFG["charges"])["trades"]}
    assert max(b["i"] for b in t[0]["buys"]) < 300 < max(b["i"] for b in t[1]["buys"])


def test_no_buying_while_the_index_is_below_its_average():
    m = market({f"S{k}": wave(seed=k, slope=0.002, noise=0.025) for k in range(40)})
    m.bench["NIFTY 50"] = np.r_[np.linspace(100, 150, 330), np.linspace(149, 90, 60), np.linspace(91, 200, 130)]
    p = params(pause="on", add="both", rsi_min=50, rsi_exit=60)
    r = simulate(m, p, CFG["charges"])
    for e in r["log"]:
        x = m.bench["NIFTY 50"][:e["i"]]
        assert e["paused"] == (x[-1] < x[-200:].mean())
        assert not (e["paused"] and (e["bought"] or e["added"]))
    assert {e["paused"] for e in r["log"]} == {True, False} and any(e["sold"] for e in r["log"] if e["paused"])
    off = simulate(m, {**p, "pause": "off"}, CFG["charges"])
    assert not any(e["paused"] for e in off["log"])


def test_portfolio_adds_up_and_shows_the_exit_rule():
    m = crash()
    m.factor[:] = 0.5                                      # shares and prices are shown as traded on the last day
    p = params(rsi_min=55, to="2021-05-14", max_exits=1)
    run = run_payload(m, p, CFG["charges"])
    h, held = run["portfolio"], [t for t in run["trades"] if t["why"] == "OPEN"]
    assert len(h["rows"]) == len(held) == run["log"][-1]["held"] > 0 and h["date"] == "2021-05-14"
    assert sum(x["value"] for x in h["rows"]) + h["cash"] == pytest.approx(h["total"], abs=1) and h["total"] == pytest.approx(run["lines"]["strategy"][-1], abs=1)
    for x in h["rows"]:
        assert x["shares"] * x["price"] == pytest.approx(x["value"], rel=1e-3) and x["shares"] == run["trades"][x["n"] - 1]["shares"]
        assert x["low"] == (x["rsi"] < 60) and x["under"] == (x["price"] < x["ma"])
    assert any(x["low"] and x["under"] for x in h["rows"])


@pytest.mark.parametrize("kw", [{}, {"slots": 30}, {"slots": 5, "rank": "rsi"}, {"add": "up"}, {"capital": 10000}])
def test_starting_today_buys_what_the_backtest_would_buy_next_morning(kw):
    paths = {f"S{k}": wave(seed=k, noise=0.02) * (1 + k % 4 * 3) for k in range(40)}
    full = market(paths)
    k = next(i for i in range(450, 520) if full.dates[i].month != full.dates[i - 1].month)                  # first session of a month
    p = params(**{"charges": "on", "slippage_pct": 0.2, "rsi_min": 55, "from": str(full.dates[k].date()), **kw})
    full.open[k] = full.close[k - 1]
    f = fresh_start(market({n: v[:k] for n, v in paths.items()}), p, CFG["charges"], CFG)
    r = simulate(full, p, CFG["charges"])
    want = [(full.symbols[t["s"]], t["buys"][0]["shares"]) for t in sorted(r["trades"], key=lambda t: t["rank"]) if t["i_in"] == k]
    assert want and [(x["s"], x["shares"]) for x in f["rows"] if x["state"] == "buy"] == want
    assert f["cash"] + sum(x["cost"] for x in f["rows"]) == pytest.approx(p["capital"], abs=0.5) and f["cash"] >= 0


# ---------------------------------------------------------------- data loader
@pytest.mark.parametrize("text, want", [
    ("Bonus 1:1", 1 / 2), ("Bonus- 1:2", 2 / 3), ("Bonus 10:1", 1 / 11),
    ("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per Share", .1),
    ("Face Value Split (Sub-Division) - From Rs10/- Per Share To Rs 2/- Per Share", .2),
    ("Bonus 1:1 / Face Value Split From Rs 10/- Per Share To Rs 2/- Per Share", .1), ("Fv Splt Frm Rs 10/- To Rs 5/-", .5),
    ("Scheme Of Arrangement - Bonus Ncrps 4:1", None), ("Bonus - 1 Debenture For 1 Equity Share Held", None), ("Dividend - Rs 12.50 Per Share", None), ("Demerger", None)])
def test_action_texts(text, want):
    assert exact_factor(text) == (want if want is None else pytest.approx(want))


def test_rights_text():
    assert rights_factor("Rights 1:1 @ Premium Rs 0/-", 351.5, 5) == pytest.approx((351.5 + 5) / 2 / 351.5)
    assert rights_factor("Rights 17:74@ Premium Rs 55 Per Share", 100, 10) == pytest.approx((7400 + 17 * 65) / 91 / 100)
    assert rights_factor("Rights 1:4 @ Premium Rs 500/-", 100, 10) is None


def test_loader_joins_renames_and_adjusts(tmp_path):
    (tmp_path / "membership").mkdir()
    d = pd.bdate_range("2021-01-01", "2022-06-30")
    k = len(d)
    rows = lambda sym, isin, px: pd.DataFrame({"date": d, "symbol": sym, "isin": isin, "series": "EQ", "open": px, "high": px, "low": px, "close": px,
                                               "prev_close": px, "volume": 1, "turnover_inr": 1.0})
    half = np.arange(k) < 200
    px = pd.concat([rows(np.where(half, "OLD", "NEW"), np.where(half, "I1", "I2"), np.where(half, 200.0, 100.0)),     # renamed on its 1:1 bonus day
                    rows("DEM", "I3", np.where(half, 300.0, 210.0)), rows("FRESH", "I9", np.full(k, 50.0))])
    for y, g in px.groupby(px["date"].dt.year):
        g.to_parquet(tmp_path / f"universe_prices_{y}.parquet")
    pd.DataFrame({"isin": ["I1", "I2", "I3"], "current_or_last_symbol": ["NEW", "NEW", "DEM"]}).to_csv(tmp_path / "membership/symbol_map.csv", index=False)
    pd.DataFrame({"current_symbol": ["NEW", "DEM", "REIT"], "symbol_at_entry": ["OLD", "DEM", "REIT"], "start": ["2015-01-01"] * 3,
                  "end": ["", "2022-01-03", ""]}).to_csv(tmp_path / "membership/intervals_NIFTY500.csv", index=False)
    pd.DataFrame({"effective_date": ["2022-02-01", "2022-02-01"], "action": ["remove", "add"], "symbol": ["NEW", "FRESH"], "current_symbol": ["NEW", "FRESH"],
                  "isin": ["I2", "I9"]}).to_csv(tmp_path / "membership/changes_NIFTY500_after_20211231.csv", index=False)
    pd.DataFrame({"ex_date": [d[200]] * 2, "symbol": ["NEW", "DEM"], "purpose": ["Bonus 1:1", "Demerger"]}).to_parquet(tmp_path / "corporate_actions.parquet")
    pd.DataFrame({"SYMBOL": ["NEW"], " FACE VALUE": [10]}).to_csv(tmp_path / "EQUITY_L.csv", index=False)
    pd.concat([pd.DataFrame({"date": d, "name": n, "close": 100.0}) for n in ("NIFTY 50", "NIFTY 500")]).to_parquet(tmp_path / "benchmarks.parquet")
    g = load({"data": {"folder": str(tmp_path)}})
    m = g.market
    assert sorted(m.symbols) == ["DEM", "FRESH", "NEW"] and g.first == "2022-01-01" and g.report["no_prices"] == ["REIT"]
    new, dem, fresh = (m.symbols.index(x) for x in ("NEW", "DEM", "FRESH"))
    assert np.allclose(m.close[:, new], 100) and np.allclose(m.close[:, dem], 210) and np.allclose(m.factor[:200, new], .5) and m.factor[200:, new].min() == 1
    out, feb = m.dates.searchsorted(pd.Timestamp("2022-01-03")), m.dates.searchsorted(pd.Timestamp("2022-02-01"))
    assert m.member[out - 1, dem] and not m.member[out, dem]
    assert m.member[feb - 1, new] and not m.member[feb, new] and m.member[feb, fresh] and not m.member[feb - 1, fresh]


def test_dropped_browser_connections_stay_quiet(capsys):
    server = Server.__new__(Server)
    for error, shown in ((ConnectionAbortedError("gone"), False), (ConnectionResetError("gone"), False), (RuntimeError("real"), True)):
        try:
            raise error
        except Exception:
            server.handle_error(None, ("127.0.0.1", 1))
        assert ("Traceback" in capsys.readouterr().err) == shown


@pytest.mark.parametrize("handler, same", [(Handler, True), (BaseHTTPRequestHandler, False)])
def test_an_older_running_copy_is_recognised(handler, same):
    server = Server(("127.0.0.1", 0), type("Quiet", (handler,), {"log_message": lambda *_: None}))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert same_version(f"http://127.0.0.1:{server.server_port}") is same
    finally:
        server.shutdown()
        server.server_close()
    assert len(VERSION) == 64


def test_price_update_swaps_the_data_only_when_it_works(monkeypatch):
    from strategy_lab.momentum500 import serve
    new = type("Got", (), {"market": market({"A": wave()})})()
    H = type("H", (Handler,), {"cfg": CFG, "got": "old", "lock": threading.Lock()})

    def broken(cfg, say):
        say("Reading")
        raise RuntimeError("NSE refused the download")
    monkeypatch.setattr(serve, "update", broken)
    H.run_update()
    assert H.got == "old" and H.job["error"] == "NSE refused the download" and not H.job["running"]
    monkeypatch.setattr(serve, "update", lambda cfg, say: (new, ["All fine"]))
    H.run_update()
    assert H.got is new and H.job["lines"] == ["All fine"] and H.job["last"] == str(new.market.dates[-1].date()) and H.job["error"] is None


def test_sold_stocks_are_followed_from_the_sale():
    from strategy_lab.momentum500.after_exit import exits, table
    paths = {f"S{k}": wave(seed=k, noise=0.03) for k in range(20)}
    m = market(paths)
    m.bench["NIFTY 500"] = m.last.mean(1)
    r = simulate(m, params(slots=5), CFG["charges"])
    x = exits(m, r)
    t = next(t for t in r["trades"] if t["why"] == "RULE")
    row, i = x.iloc[0], t["i_out"]
    later = m.dates.searchsorted(m.dates[i] + pd.DateOffset(months=3), side="right") - 1
    assert len(x) == sum(t["why"] == "RULE" for t in r["trades"]) >= 5 and row["3m"] == pytest.approx(m.close[later, t["s"]] / m.open[i, t["s"]] - 1)
    last = x[x["sold"] + pd.DateOffset(months=12) > m.dates[-1]]
    assert last["12m"].isna().all() and last["now"].notna().any()
    log = next(e for e in r["log"] if e["i"] == i)
    assert row["instead"] == (m.symbols[log["bought"][0]] if log["bought"] else None)
    assert len(table(x))


def test_first_stretch_can_be_skipped_for_stocks_sold_before():
    n = 400
    up = np.linspace(100, 200, n)
    dip = np.r_[np.full(n - 130, 200.0), np.linspace(200, 120, 60), np.linspace(120, 260, 70)]                 # down 6 to 3 months ago, up since
    m = market({"UP": up, "DIP": dip})
    ok = lambda sold=(), **kw: screen(m, params(rsi_min=0, **kw), n - 1, sold)["ok"].tolist()
    assert ok() == ok((1,)) == ok((0,), first_up="new") == [True, False]
    assert ok((1,), first_up="new") == ok(first_up="none") == [True, True]


def test_sold_stocks_come_back_sooner_without_the_first_stretch():
    m = market({f"S{k}": wave(seed=k, slope=0.001, noise=0.03) for k in range(20)})
    for start in ("all", "new"):
        r = simulate(m, params(slots=5, first_up=start), CFG["charges"])
        for t in r["trades"]:
            before = {x["s"] for x in r["trades"] if x["i_out"] is not None and x["i_out"] <= t["i_in"]}
            assert t["steps_in"][0] > 0 or start == "new" and t["s"] in before
    assert any(t["steps_in"][0] <= 0 for t in r["trades"])
