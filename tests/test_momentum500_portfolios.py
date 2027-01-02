from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from strategy_lab.momentum500 import check_params, defaults, load_config
from strategy_lab.momentum500.engine import Market
from strategy_lab.momentum500.portfolios import FILE, Refused, answer, month_end, read, replay

CFG = load_config()
P = check_params(CFG, {**defaults(CFG), "from": "2021-01-01", "to": "2021-12-31"})[0]


def got(tmp_path, paths, end="2021-03-31", factor=None, acts=(), tickers=None):
    close = np.column_stack(list(paths.values())).astype(float)
    dates = pd.bdate_range(end=end, periods=len(close))
    factor = np.ones_like(close) if factor is None else factor
    m = Market(dates, list(paths), close, close * factor, factor, np.ones(close.shape, bool), {"NIFTY 500": np.linspace(100, 110, len(close)), "NIFTY 50": np.linspace(100, 110, len(close))})
    return SimpleNamespace(market=m, folder=str(tmp_path), report={"tickers": tickers or {}, "actions": pd.DataFrame(list(acts), columns=["date", "symbol", "kind", "purpose", "j", "factor", "move"])})


N = 300
UP, FALL = np.linspace(100, 300, N), {k: np.r_[np.linspace(100, 200, N - 60), np.linspace(200, 200 - 20 * k, 60)] for k in (1, 2, 3)}
NOW = date(2021, 4, 1)


class Book:
    def __init__(self, g, p=P, today=NOW):
        self.g, self.p, self.today, self.id = g, p, today, None

    def __call__(self, do, **kw):
        out = answer(self.g, {"do": do, "id": self.id, **kw}, self.p, CFG, self.today)
        self.id = out["view"] and out["view"]["id"]
        return out

    def buy(self, s, day, shares=10, price=100, side="buy"):
        return self("trade", side=side, s=s, date=day, shares=shares, price=price)["view"]


def test_several_named_portfolios_are_kept(tmp_path):
    b = Book(got(tmp_path, {"UP": UP}))
    b("create", name="  Long   term ", money=100000, slots=10)
    b.buy("up", "2021-03-01", price=270)
    out = b("create", name="Portfolio 2", money="50000", slots="5")
    assert [(x["name"], x["stocks"]) for x in out["list"]] == [("Long term", 1), ("Portfolio 2", 0)] and out["view"]["name"] == "Portfolio 2"
    for bad in ({"name": "long TERM", "money": 1, "slots": 1}, {"name": "", "money": 1, "slots": 1}, {"name": "x", "money": "nan", "slots": 1}, {"name": "x", "money": 1, "slots": 1.5}):
        with pytest.raises(Refused):
            b("create", **bad)
    again = Book(got(tmp_path, {"UP": UP}))("show")                            # a restart reads the same file
    assert len(again["list"]) == 2
    assert b("edit", name="Short", money=60000, slots=6)["view"]["money"] == 60000
    assert [x["name"] for x in b("delete")["list"]] == ["Long term"]
    assert "Short" in (tmp_path / (FILE + ".bak")).read_text()                  # the version before the last change


def test_a_damaged_file_is_never_overwritten(tmp_path):
    (tmp_path / FILE).write_text("{broken")
    with pytest.raises(Refused):
        Book(got(tmp_path, {"UP": UP}))("create", name="A", money=1, slots=1)
    assert (tmp_path / FILE).read_text() == "{broken"


def test_profit_cash_and_months_add_up(tmp_path):
    b = Book(got(tmp_path, {"UP": UP}))
    b("create", name="A", money=10000, slots=5)
    b.buy("UP", "2021-02-01", 10, 200)
    b.buy("UP", "2021-02-15", 10, 240)
    v = b.buy("UP", "2021-03-10", 5, 300, "sell")
    assert v["rows"][0]["shares"] == 15 and v["rows"][0]["avg"] == 220 and v["taken"] == 400 and v["cash"] == 10000 - 4400 + 1500
    assert v["profit"] == pytest.approx(400 + 15 * 80) and v["total"] == pytest.approx(10000 + v["profit"])
    assert [x["to"] for x in v["months"]] == ["2021-03-31", "2021-02-26"] and sum(x["profit"] for x in v["months"]) == pytest.approx(v["profit"]) and v["months"][0]["all"] == v["profit"]


@pytest.mark.parametrize("kw", [{"s": "NOPE"}, {"date": "2021-03-06"}, {"date": "2021-04-02"}, {"date": "1999-01-01"}, {"date": ""}, {"shares": 0}, {"shares": 1.5}, {"price": -1}, {"side": "sell", "shares": 11}, {"side": "sell", "date": "2021-02-26", "shares": 1}])
def test_wrong_entries_are_refused_and_not_saved(tmp_path, kw):
    b = Book(got(tmp_path, {"UP": UP}))
    b("create", name="A", money=10000, slots=5)
    first = b.buy("UP", "2021-03-01")["trades"][0]["id"]
    with pytest.raises(Refused):
        b("trade", **{"side": "buy", "s": "UP", "date": "2021-03-02", "shares": 1, "price": 100, **kw})
    assert len(read(tmp_path)[0]["trades"]) == 1
    b.buy("UP", "2021-03-03", 10, 110, "sell")
    with pytest.raises(Refused):                                               # its sale would have nothing to sell
        b("untrade", trade=first)


def test_two_exits_a_month_and_the_rest_wait(tmp_path):
    b = Book(got(tmp_path, {"UP": UP, **{f"F{k}": x for k, x in FALL.items()}}))
    b("create", name="A", money=10000, slots=4)
    for s in ("UP", "F1", "F2", "F3"):
        v = b.buy(s, "2021-03-01", 5, 200)
    plan = v["plan"]
    assert plan["due"] and plan["date"] == "2021-03-31" and plan["month"] == "2021-04-01"
    rsi = b.g.market.rsi_at(14, N - 1)
    order = [s for s in sorted(("F1", "F2", "F3"), key=lambda s: rsi[b.g.market.symbols.index(s)])]
    assert [x["s"] for x in plan["sell"]] == order[:2] and [x["s"] for x in plan["wait"]] == order[2:] and plan["places"] == 2
    v = b.buy(order[0], "2021-04-01", 5, 180, "sell")                           # one is done: the limit does not move on to the third
    assert v["plan"]["done"] == order[:1] and [x["s"] for x in v["plan"]["sell"]] == order[1:2] and [x["s"] for x in v["plan"]["wait"]] == order[2:]
    v = b.buy(order[1], "2021-04-01", 5, 180, "sell")
    assert not v["plan"]["sell"] and [x["s"] for x in v["plan"]["wait"]] == order[2:]
    b.p = {**P, "max_exits": 3}
    assert [x["s"] for x in b("show")["view"]["plan"]["sell"]] == order[2:]


def test_stocks_bought_after_the_check_wait_for_the_next(tmp_path):
    g = got(tmp_path, {"UP": UP, "F3": FALL[3], "F2": FALL[2]}, end="2021-04-07")
    b = Book(g, today=date(2021, 4, 8))
    b("create", name="A", money=10000, slots=4)
    v = b.buy("F3", "2021-04-05", 5, 140)
    assert not v["plan"]["due"] and v["plan"]["date"] == "2021-04-07" and v["plan"]["next"] == "2021-05-01"         # started after the check: a preview
    v = b.buy("F2", "2021-03-10", 5, 180)
    assert v["plan"]["due"] and v["plan"]["date"] == "2021-03-31" and v["plan"]["late"] == ["F3"] and [x["s"] for x in v["plan"]["sell"]] == ["F2"] and v["plan"]["next"] == "2021-05-01"


@pytest.mark.parametrize("end, today, want", [("2021-03-31", "2021-03-31", "2021-03-31"), ("2021-03-30", "2021-03-30", "2021-02-26"), ("2021-03-30", "2021-04-01", "2021-03-30"), ("2021-03-15", "2021-04-05", "2021-02-26"), ("2021-04-05", "2021-04-05", "2021-03-31")])
def test_the_check_uses_the_last_close_of_a_finished_month(tmp_path, end, today, want):
    m = got(tmp_path, {"UP": UP}, end=end).market
    assert str(m.dates[month_end(m, date.fromisoformat(today))].date()) == want


def test_replacements_share_the_money_and_skip_what_is_held(tmp_path):
    jump = {f"J{k}": UP * np.r_[np.ones(N - 1), 1 + k / 50] for k in range(4)}
    b = Book(got(tmp_path, {**jump, "F3": FALL[3]}))
    b("create", name="A", money=12000, slots=3)
    b.buy("F3", "2021-03-01", 20, 200)
    v = b.buy("J3", "2021-03-01", 10, 270)
    plan = v["plan"]
    assert plan["places"] == 2 and [x["s"] for x in plan["buy"]] == ["J2", "J1", "J0"] and plan["money"] == pytest.approx(12000 - 4000 - 2700 + 20 * 140)
    assert all(0 < x["cost"] <= min(v["total"] / 3, plan["money"] / 2) for x in plan["buy"])
    b.p = {**P, "pause": "on"}
    b.g.market.bench["NIFTY 50"] = np.linspace(110, 100, N)
    assert b("show")["view"]["plan"]["buy"] == []


def test_split_changes_shares_but_a_demerger_does_not(tmp_path):
    i = N - 10
    flat = np.r_[np.full(i, 100.0), np.full(10, 50.0)]
    factor = np.ones((N, 2))
    factor[:i] = 0.5
    day = str(pd.bdate_range(end="2021-03-31", periods=N)[i].date())
    acts = [(day, "S", "split/bonus", "split", 0, 0.5, 0.5), (day, "D", "demerger", "Demerger", 1, 0.5, 0.5)]
    b = Book(got(tmp_path, {"S": flat, "D": flat}, factor=factor, acts=acts))
    b("create", name="A", money=10000, slots=4)
    b.buy("S", "2021-03-01", 11)
    v = b.buy("D", "2021-03-01", 10)
    s, d = (next(x for x in v["rows"] if x["s"] == k) for k in "SD")
    assert (s["shares"], s["avg"], s["profit"]) == (22, 50, 0) and (d["shares"], d["avg"], d["profit"]) == (10, 100, -500) and "Demerger" in d["notes"][0]
    assert sum(x["profit"] for x in v["months"]) == -500 and not any(t["note"] for t in v["trades"])
    assert replay([{"date": "2021-01-01", "side": "buy", "shares": 3, "price": 10}], [("2021-02-01", 1.5)])["qty"] == 4


def test_a_renamed_stock_keeps_its_history(tmp_path):
    b = Book(got(tmp_path, {"OLD": UP}))
    b("create", name="A", money=10000, slots=4)
    b.buy("OLD", "2021-03-01")
    b.g = got(tmp_path, {"NEW": UP}, tickers={"OLD": "NEW"})
    v = b.buy("OLD", "2021-03-02")
    assert [(x["s"], x["shares"]) for x in v["rows"]] == [("NEW", 20)]
    assert "Check the price" in v["trades"][0]["note"]


def test_later_prices_do_not_change_a_check(tmp_path):
    """Month ends on a Thursday before a holiday Friday: the next week's prices make that week finished, the check stays as it was."""
    rng = np.random.default_rng(4)
    paths = {f"R{k}": 100 * np.exp(np.cumsum(rng.normal(0, 0.02, N))) for k in range(30)}
    full = got(tmp_path, paths, end="2024-04-05")
    keep = full.market.dates != "2024-03-29"
    cut = lambda n: Market(*(x[keep][:n] if k != 1 else full.market.symbols for k, x in enumerate((full.market.dates, None, full.market.open, full.market.close, full.market.factor, full.market.member))), {k: v[keep][:n] for k, v in full.market.bench.items()})
    now, plans = date(2024, 4, 1), []
    for n in (N - 6, N - 1):
        b = Book(SimpleNamespace(market=cut(n), folder=str(tmp_path), report=full.report), today=now)
        if n == N - 6:
            b("create", name="A", money=1e6, slots=31)
            for s in paths:
                v = b.buy(s, "2024-02-01", 10, 100)
        else:
            b.today = date(2024, 4, 8)
            v = b("show")["view"]
        assert v["plan"]["date"] == "2024-03-28"
        plans.append([(x["s"], x["rsi"]) for k in ("sell", "wait") for x in v["plan"][k]])
    assert plans[0] == plans[1] and len(plans[0]) > 2
