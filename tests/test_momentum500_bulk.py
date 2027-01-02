import base64
import io
from datetime import date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from strategy_lab.momentum500 import check_params, defaults, load_config
from strategy_lab.momentum500.bulk import Unreadable, parse
from strategy_lab.momentum500.data import Loaded
from strategy_lab.momentum500.engine import Market
from strategy_lab.momentum500.outside import find, wide
from strategy_lab.momentum500.portfolios import Refused, answer, read

CFG = load_config()
P = check_params(CFG, {**defaults(CFG), "from": "2021-01-01", "to": "2021-12-31"})[0]
NOW, N = date(2021, 4, 1), 300
DAYS = pd.bdate_range(end="2021-03-31", periods=N)
UP, DOWN = np.linspace(100, 300, N), np.r_[np.linspace(100, 200, N - 60), np.linspace(200, 120, 60)]
CUT = N - 30                                               # OUT splits 5 for 1 here, with a new ISIN, and is renamed later


@pytest.fixture
def g(tmp_path):
    close = np.column_stack([UP, DOWN, UP * np.r_[np.ones(N - 1), 1.05]])
    m = Market(DAYS, ["UP", "DOWN", "BEST"], close, close, np.ones_like(close), np.ones(close.shape, bool), {k: np.linspace(100, 110, N) for k in ("NIFTY 500", "NIFTY 50")})
    def rows(symbol, isin, px, days=DAYS):
        return pd.DataFrame({"date": days, "symbol": symbol, "isin": isin, "series": "EQ", "open": px, "high": px, "low": px, "close": px, "prev_close": px, "volume": 1, "turnover_inr": 1.0})
    i = np.arange(N)
    px = pd.concat([rows("UP", "INE000000001", UP), rows(np.where(i < N - 10, "OUT", "OUTNEW"), np.where(i < CUT, "INE000000019", "INE000000027"), np.where(i < CUT, DOWN * 5, DOWN)),
                    rows("IPO", "INE000000035", UP[-40:], DAYS[-40:])])
    for y, d in px.groupby(px["date"].dt.year):
        d.to_parquet(tmp_path / f"prices_{y}.parquet", index=False)
    pd.DataFrame({"ex_date": [DAYS[CUT]], "symbol": ["OUTNEW"], "purpose": ["Face Value Split From Rs 10 To Rs 2"]}).to_parquet(tmp_path / "corporate_actions.parquet")
    pd.DataFrame({"SYMBOL": ["OUTNEW", "UP"], "NAME OF COMPANY": ["Outside & Sons Limited", "Up Limited"], " FACE VALUE": [2, 10]}).to_csv(tmp_path / "EQUITY_L.csv", index=False)
    return Loaded(m, "2021-01-01", str(tmp_path), {}, {"tickers": {}, "actions": pd.DataFrame(columns=["date", "symbol", "kind", "purpose", "j", "factor", "move"])})


def csv_of(*rows, head="Symbol,ISIN,Date,Buy or sell,Shares,Price"):
    return "\r\n".join([head, *rows]).encode()


def ask(g, do, **kw):
    return answer(g, {"do": do, "id": None, **kw}, P, CFG, NOW)


def preview(g, raw, name="x.csv", **kw):
    return ask(g, "preview", file=base64.b64encode(raw).decode(), filename=name, **kw)


def test_files_in_several_shapes():
    rows, notes = parse(csv_of('abc,,15-03-2024,BUY,"1,000",₹ 381.50', "", "abc,,16/03/2024,s,5,10"), "x.csv")
    assert [(r["n"], r["s"], r["date"], r["side"], r["shares"], r["price"]) for r in rows] == [(2, "abc", "2024-03-15", "buy", 1000, 381.5), (4, "abc", "2024-03-16", "sell", 5, 10)]
    assert "day, month, year" in notes[0]
    assert parse(csv_of("a,,03/15/2024,buy,1,1", "a,,03/04/2024,buy,1,1"), "x.csv")[0][1]["date"] == "2024-03-04"
    broker = b"\xef\xbb\xbfTrades of a client\n\nsymbol;isin;trade_date;exchange;trade_type;quantity;price;trade_id\nABC;INE1;2024-03-15;NSE;buy;10;5.5;1\n"
    assert parse(broker, "x.csv")[0][0] | {"n": 0} == {"n": 0, "s": "ABC", "isin": "INE1", "date": "2024-03-15", "side": "buy", "shares": 10, "price": 5.5, "bad": []}
    assert [parse(csv_of(f"a,,{d},buy,1,1"), "x.csv")[0][0]["date"] for d in ("15 Mar 2024", "15-Mar-24", "2024-03-15 09:15:00", "31-02-2024", "")] == ["2024-03-15"] * 3 + [None] * 2
    api = b"tradingSymbol,isin,transactionType,tradedQuantity,tradedPrice,exchangeTime\nABC,INE1,SELL,10,5.5,2024-03-15 10:00:00\n"
    assert parse(api, "x.csv")[0][0] | {"n": 0} == {"n": 0, "s": "ABC", "isin": "INE1", "date": "2024-03-15", "side": "sell", "shares": 10, "price": 5.5, "bad": []}
    sheet = b"Script\tDate\tBuy/Sell\tShares\tPrice\tNote\nAAA\t16-11-2026\tBUY\t200\t42\t\nAAA\t20-07-2026\tBUY\t142\t105\tIPO\nBBB\t14-07-2026\tBUY\t1\t2819.3\n"
    for raw, name in ((sheet, "x.txt"), (sheet.replace(b"\t", b","), "x.csv")):
        assert [(r["s"], r["date"], r["side"], r["shares"], r["price"], r["bad"]) for r in parse(raw, name)[0]] == [
            ("AAA", "2026-11-16", "buy", 200, 42, []), ("AAA", "2026-07-20", "buy", 142, 105, []), ("BBB", "2026-07-14", "buy", 1, 2819.3, [])]
    for raw, name in ((b"Symbol,Date\nA,1", "x.csv"), (b"", "x.csv"), (b"PK\x03\x04bad", "x.xlsx"), (csv_of(), "x.csv"), (b"\xd0\xcf", "x.xls")):
        with pytest.raises(Unreadable):
            parse(raw, name)


def test_excel_file():
    from openpyxl import Workbook
    book = Workbook()
    book.active.append(["My notes"])
    s = book.create_sheet("Trades")
    s.append(["Stock name", "Trade date", "Qty", "Avg. price"])
    s.append(["Up Ltd", datetime(2024, 3, 15), 10, 381.5])
    out = io.BytesIO()
    book.save(out)
    rows, notes = parse(out.getvalue(), "Mine.XLSX")
    assert rows[0] | {"n": 2} == {"n": 2, "s": "Up Ltd", "isin": "", "date": "2024-03-15", "side": "buy", "shares": 10, "price": 381.5, "bad": []} and "taken as a buy" in notes[0]


@pytest.mark.parametrize("text, isin, want", [("UP", "", "UP"), ("up-eq", "", "UP"), ("NSE:UP", "", "UP"), ("OUT", "", "OUTNEW"), ("anything", "INE000000019", "OUTNEW"), ("INE000000027", "", "OUTNEW"),
                                            ("outside and sons ltd.", "", "OUTNEW"), ("IPO.NS", "", "IPO"), ("NOPE", "", None), ("", "", None)])
def test_stocks_are_found_by_old_ticker_isin_or_name(g, text, isin, want):
    assert find(g, text, isin) == want


def test_outside_stocks_never_touch_the_backtest_market(g):
    w = wide(g, CFG, ["OUT", "UP", "NOPE"])
    assert g.market.symbols == ["UP", "DOWN", "BEST"] and w.market.symbols == ["UP", "DOWN", "BEST", "OUTNEW"] and not w.market.member[:, 3].any()
    np.testing.assert_allclose(w.market.close[:, 3], DOWN)
    assert wide(g, CFG, ["OUTNEW"]) is w and wide(g, CFG, ["UP"]) is g


def test_preview_marks_each_row_and_saves_nothing(g, tmp_path):
    d = lambda i: str(DAYS[i].date())
    at = lambda i: round(float(DOWN[i]) * 5, 2)
    raw = csv_of(f"UP,,{d(200)},buy,10,{UP[200]:.2f}", f"OUT,,{d(200)},buy,10,{at(200)}", f"OUT,,{d(201)},buy,50,{DOWN[201]:.2f}", f"OUT,,{d(201)},buy,7,{DOWN[201]:.2f}", f"UP,,{d(210)},buy,10,900",
                 f"UP,,2021-03-06,buy,1,290", f"UP,,{d(250)},sell,25,{UP[250]:.2f}", f"NOPE,,{d(200)},buy,1,10", f"UP,,{d(200)},hold,1,x", f"IPO,,{d(250)},buy,5,240", f"UP,,{d(200)},buy,5,0")
    out = preview(g, raw)
    assert [x["state"] for x in out["rows"]] == ["ok", "ok", "look", "bad", "look", "bad", "bad", "unknown", "bad", "look", "bad"]
    assert (out["rows"][2]["shares"], out["rows"][2]["price"]) == (10, pytest.approx(DOWN[201] * 5, abs=.03)) and "only 20 were held" in out["rows"][6]["say"] and "bonus" in out["rows"][10]["say"]
    assert out["stocks"] == 3 and out["outside"] == ["IPO", "OUTNEW"] and read(tmp_path) == []
    assert preview(g, raw, fixes={"NOPE": "best"})["rows"][7]["s"] == "BEST"


def test_import_then_the_same_file_again(g):
    d = str(DAYS[200].date())
    raw = csv_of(*[f"{s},,{d},buy,10,{p:.2f}" for s, p in (("UP", UP[200]), ("UP", UP[200]), ("DOWN", DOWN[200]), ("OUT", DOWN[200] * 5))], f"BSEONLY,,{d},buy,10,50")
    rows = lambda out, *states: [{**{k: x[k] for k in ("s", "date", "side", "shares", "price")}, "free": x["state"] == "unknown"} for x in out["rows"] if x["state"] in states]
    first = preview(g, raw)
    v = ask(g, "import", name="Old", money="", slots="", rows=rows(first, "ok", "look", "unknown"))["view"]
    held = {x["s"]: x for x in v["rows"]}
    assert v["slots"] == 4 and v["cash"] == pytest.approx(0, abs=1) and held["UP"]["shares"] == 20 and held["OUTNEW"]["shares"] == 50
    assert held["OUTNEW"]["outside"] and held["OUTNEW"]["mom"] is not None and held["OUTNEW"]["now"] is None and not held["UP"]["outside"]
    assert held["BSEONLY"]["profit"] == 0 and held["BSEONLY"]["rsi"] is None
    sell = v["plan"]["sell"]
    assert {x["s"] for x in sell} == {"DOWN", "OUTNEW"} and sell[0]["to"] == {"s": "BEST", "rank": 1} and sell[1]["to"] is None and sell[0]["mom"] is not None
    assert sum(x["profit"] for x in v["months"]) == pytest.approx(v["profit"], abs=.05)
    again = preview(g, raw, id=v["id"])
    assert [x["state"] for x in again["rows"]] == ["twice"] * 5
    with pytest.raises(Refused):
        ask(g, "import", name="old", rows=rows(first, "ok"))
    more = ask(g, "import", id=v["id"], rows=rows(first, "ok"))["view"]
    assert more["cash"] == pytest.approx(0, abs=1) and len(more["trades"]) == 9


def test_all_or_nothing(g, tmp_path):
    d = str(DAYS[200].date())
    with pytest.raises(Refused):
        ask(g, "import", name="A", rows=[{"s": "UP", "date": d, "side": "buy", "shares": 1, "price": 230}, {"s": "UP", "date": d, "side": "sell", "shares": 2, "price": 230}])
    assert read(tmp_path) == []


@pytest.mark.parametrize("member_then, flagged", [(False, False), (True, True)])
def test_only_a_stock_that_left_the_index_is_sold_for_leaving(g, member_then, flagged):
    g.market.member[:, 0] = False
    g.market.member[:250, 0] = member_then
    ask(g, "import", name="A", rows=[{"s": "UP", "date": str(DAYS[200].date()), "side": "buy", "shares": 1, "price": 230}])
    v = answer(g, {"do": "show", "id": None}, {**P, "left_index": "sell"}, CFG, NOW)["view"]
    assert bool(v["rows"][0]["now"]) is flagged
