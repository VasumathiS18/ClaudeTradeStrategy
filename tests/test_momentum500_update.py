import io
import json
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

from strategy_lab.momentum500 import update as up

NAMES = {"AAA": "INE000A01011", "BBB": "INE000B01011", "CCC": "INE000C01011"}
DAYS = pd.to_datetime(["2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31", "2027-01-01", "2027-01-04"])
LIST = "indices/ind_nifty500list.csv"


def price(day, symbol, isin, close, series="EQ"):
    return {"date": pd.Timestamp(day), "symbol": symbol, "isin": isin, "series": series, "open": close, "high": close, "low": close, "close": close, "prev_close": close,
            "volume": 10, "turnover_inr": 1000.0}


def session(day, **changed):
    """The rows of one day: three members and a stranger."""
    k = float(DAYS.get_loc(day))
    rows = [price(day, s, i, 100.0 + k) for s, i in NAMES.items()] + [price(day, "ZZZ", "INE000Z01011", 5.0)]
    return pd.DataFrame([{**r, **changed.get(r["symbol"], {})} for r in rows])


class NSE:
    """A made-up NSE. Every address asked for is kept in `asked`."""
    def __init__(self, days=DAYS, opened=DAYS, **changed):
        self.days, self.opened, self.changed, self.asked, self.actions, self.refuse = list(days), list(opened), changed, [], [], None
        self.members = [*NAMES] + [f"M{i}" for i in range(400)]

    def __call__(self, url, form=None):
        self.asked.append(url)
        if self.refuse and self.refuse in url:
            raise up.Refused("refused")
        if "BhavCopy" in url:
            day = pd.Timestamp(url.split("_0_0_0_")[1][:8])
            if day not in self.days:
                return None
            d = session(day, **self.changed).rename(columns={v: k for k, v in up.PRICE_COLUMNS.items()})
            d["TradDt"] = d["TradDt"].dt.strftime("%Y-%m-%d")
            warrant = d.iloc[:1].assign(SctySrs="W1", ClsPric=1.0)
            out = io.BytesIO()
            with zipfile.ZipFile(out, "w") as z:
                z.writestr("x.csv", pd.concat([d, warrant]).to_csv(index=False))
            return out.getvalue()
        if "BackPage" in url:
            year, tri = int(form.split("01-Jan-")[1][:4]), "Return" in url
            when, value = ("Date", "TotalReturnsIndex") if tri else ("HistoricalDate", "CLOSE")
            rows = [{when: f"{d:%d %b %Y}", value: "1,000.5"} for d in self.opened if d.year == year]
            return json.dumps({"d": json.dumps(rows)}).encode()
        if "corporateActions" in url:
            a, b = (pd.to_datetime(url.split(k)[1][:10], format="%d-%m-%Y") for k in ("from_date=", "to_date="))
            return json.dumps([x for x in self.actions if a <= pd.to_datetime(x["exDate"], format="%d-%b-%Y") <= b]).encode()
        if url.endswith(LIST):
            return pd.DataFrame({"Symbol": self.members, "ISIN Code": ""}).to_csv(index=False).encode()
        if url.endswith("EQUITY_L.csv"):
            return companies([*NAMES, "ZZZ"]).to_csv(index=False).encode()
        return b""


def companies(names, face=10):
    return pd.DataFrame({"SYMBOL": names, "NAME OF COMPANY": names, " FACE VALUE": face})


def action(day, symbol, subject):
    return {"exDate": f"{pd.Timestamp(day):%d-%b-%Y}", "symbol": symbol, "subject": subject, "series": "EQ"}


@pytest.fixture
def folder(tmp_path):
    """Saved data up to 30 December 2026."""
    (tmp_path / "membership").mkdir()
    px = pd.concat([session(d) for d in DAYS[:3]], ignore_index=True).astype({"date": "datetime64[ms]"})
    px.to_parquet(tmp_path / "prices_2026.parquet", index=False)
    px[px["symbol"] != "ZZZ"].reset_index(drop=True).to_parquet(tmp_path / "universe_prices_2026.parquet", index=False)
    pd.DataFrame([(d, n, 1000.5) for n in ("NIFTY 50", "NIFTY 50 TRI", "NIFTY 500", "NIFTY 500 TRI") for d in DAYS[:3]], columns=["date", "name", "close"]).to_parquet(
        tmp_path / "benchmarks.parquet", index=False)
    acts = pd.DataFrame({"ex_date": pd.to_datetime(["2026-05-04"]), "symbol": ["AAA"], "purpose": ["Dividend - Rs 2 Per Share"]})
    acts.to_parquet(tmp_path / "corporate_actions.parquet", index=False)
    companies([*NAMES, "ZZZ"]).to_csv(tmp_path / "EQUITY_L.csv", index=False)
    pd.DataFrame({"isin": NAMES.values(), "symbol": [*NAMES], "current_or_last_symbol": [*NAMES]}).to_csv(tmp_path / "membership" / "symbol_map.csv", index=False)
    pd.DataFrame({"current_symbol": [*NAMES], "start": "2015-01-01", "end": None}).to_csv(tmp_path / "membership" / "intervals_NIFTY500.csv", index=False)
    return tmp_path


def run(folder, nse, today="2027-01-04"):
    return up.update({"data": {"folder": str(folder), "manual_factors": []}}, lambda text: None, nse, date.fromisoformat(today))


def state(folder):
    return {str(f.relative_to(folder)): f.read_bytes() for f in folder.rglob("*") if f.is_file()}


def test_new_days_are_added_across_the_year_end(folder):
    members = {k: v for k, v in state(folder).items() if "membership" in k}
    g, lines = run(folder, NSE())
    assert list(g.market.dates) == list(DAYS) and lines[0] == "Prices now run to Mon 4 Jan 2027. Added 3 days."
    new, old = (pd.read_parquet(folder / f"universe_prices_{y}.parquet") for y in (2027, 2026))
    assert (new.dtypes == old.dtypes).all() and len(old) == 12 and len(new) == 6
    assert set(new["symbol"]) == set(NAMES) and set(new["series"]) == {"EQ"}                  # no stranger, no warrant
    assert len(pd.read_parquet(folder / "prices_2027.parquet")) == 8
    assert {k: v for k, v in state(folder).items() if "membership" in k} == members and not (folder / "_update").exists()


def test_second_press_changes_nothing(folder):
    run(folder, NSE())
    before = state(folder)
    nse = NSE()
    _, lines = run(folder, nse)
    assert state(folder) == before and lines[0] == "No new prices. They run to Mon 4 Jan 2027."
    assert not any("BhavCopy" in u for u in nse.asked)


def test_a_day_not_yet_published_is_tried_again(folder):
    _, lines = run(folder, NSE(days=DAYS[:5]))
    assert any("Mon 4 Jan 2027" in x and "yet to publish" in x for x in lines)
    g, _ = run(folder, NSE())
    assert g.market.dates[-1] == DAYS[-1]


def test_a_gap_is_reported_and_filled_later(folder):
    _, lines = run(folder, NSE(days=DAYS.delete(3)))
    assert any("Thu 31 Dec 2026 are missing although the market was open" in x for x in lines)
    g, lines = run(folder, NSE())
    assert list(g.market.dates) == list(DAYS) and not any("missing although" in x for x in lines)


def test_a_holiday_is_not_called_missing(folder):
    _, lines = run(folder, NSE(days=DAYS.delete(4), opened=DAYS.delete(4)))
    assert not any("1 Jan" in x for x in lines)


@pytest.mark.parametrize("where", ["BackPage", "20270104", "corporateActions", LIST, "EQUITY_L"])
def test_a_refusal_changes_nothing(folder, where):
    before, nse = state(folder), NSE()
    nse.refuse = where
    with pytest.raises(up.Refused):
        run(folder, nse)
    assert state(folder) == before


def test_old_files_come_back_when_loading_fails(folder, monkeypatch):
    before = state(folder)
    monkeypatch.setattr(up, "load", lambda cfg: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run(folder, NSE())
    assert state(folder) == before


def test_a_replacement_cut_short_is_undone_first(folder):
    before = state(folder)
    old = folder / "_update" / "old"
    old.mkdir(parents=True)
    (old / "files.json").write_text(json.dumps(["benchmarks.parquet", "prices_2027.parquet"]))
    (old / "benchmarks.parquet").write_bytes(before["benchmarks.parquet"])
    (folder / "benchmarks.parquet").write_bytes(b"half")
    (folder / "prices_2027.parquet").write_bytes(b"half")
    up.put_back(folder / "_update", folder)
    assert state(folder) == before


def test_wrong_or_short_price_file_is_refused(folder):
    nse = NSE()
    before, stale = state(folder), nse(f"{up.ARCHIVE}cm/BhavCopy_NSE_CM_0_0_0_20261230_F_0000.csv.zip")
    with pytest.raises(ValueError, match="unexpected form"):
        run(folder, lambda url, form=None: stale if "BhavCopy" in url else nse(url, form))
    assert state(folder) == before


def test_corporate_actions_are_fetched_again(folder):
    nse = NSE()
    nse.actions = [action("2027-01-04", "AAA", "Bonus 1:1"), action("2027-02-10", "BBB", "Dividend - Re 1"), action("2027-01-04", "CCC", "Scheme Of Arrangement"),
                   action("2027-01-04", "BBB", "Annual General Meeting")]
    nse.changed = {"AAA": {"close": 50.0, "open": 50.0}}
    g, lines = run(folder, nse)
    acts = pd.read_parquet(folder / "corporate_actions.parquet")
    assert list(acts["symbol"]) == ["AAA", "AAA", "CCC", "BBB"]                               # May stays, the meeting is left out
    assert g.market.factor[0, g.market.symbols.index("AAA")] == 0.5
    assert any("CCC filed" in x and "not adjusted" in x for x in lines)
    nse.actions = nse.actions[1:]                                                             # NSE withdraws the bonus
    g, _ = run(folder, nse)
    assert g.market.factor[0, g.market.symbols.index("AAA")] == 1


def test_renames_new_isins_gaps_and_big_moves_are_reported(folder):
    nse = NSE(AAA={"symbol": "AAANEW"}, BBB={"isin": "INE000B01029", "close": 30.0})
    nse.members = ["AAANEW", "BBB", "NEWCO"] + nse.members[3:]
    g, lines = run(folder, nse)
    text = "\n".join(lines)
    assert "AAA now trades as AAANEW." in text and "BBB has a new ISIN, INE000B01029" in text and "BBB moved -7" in text
    assert "not in our members: M0" in text and "NEWCO" in text and "not in NSE's NIFTY 500 list: CCC." in text
    assert "perhaps renamed: AAANEW" in text
    assert len(g.market.symbols) == 3 and not np.isnan(g.market.close).any()                  # both are still the same companies


def test_member_without_a_price_is_named(folder):
    _, lines = run(folder, NSE(CCC={"series": "GB"}))
    assert sum("No trade on" in x and x.endswith("CCC.") for x in lines) == 3


def test_new_companies_are_added_but_saved_face_values_stay(folder):
    companies(["AAA", "BBB", "CCC"], face=2).to_csv(folder / "EQUITY_L.csv", index=False)
    run(folder, NSE())
    d = pd.read_csv(folder / "EQUITY_L.csv").rename(columns=str.strip).set_index("SYMBOL")["FACE VALUE"]
    assert d.to_dict() == {"AAA": 2, "BBB": 2, "CCC": 2, "ZZZ": 10}


@pytest.mark.parametrize("code", [401, 403, 429])
def test_a_block_is_asked_only_once(monkeypatch, code):
    asked = []
    monkeypatch.setattr(up.time, "sleep", lambda s: None)
    monkeypatch.setattr(up.requests.Session, "get", lambda self, url, **k: asked.append(url) or type("R", (), {"status_code": code, "content": b""}))
    with pytest.raises(up.Refused, match="Nothing was changed"):
        up.polite_get()("https://nsearchives.nseindia.com/x")
    assert len(asked) == 1


def test_only_one_update_at_a_time(folder):
    with up.busy, pytest.raises(RuntimeError, match="already running"):
        run(folder, NSE())
