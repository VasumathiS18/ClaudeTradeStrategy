import json
from datetime import date

from strategy_lab.momentum500 import defaults, load_config
from strategy_lab.momentum500.scores import company_scores, momentum, points, quality

CFG = load_config()
P = defaults(CFG)
DIVIS = {"PE": 103.3, "PB": 19.3, "ROE": 15.32, "ROCE": 18.96, "DEBT": 0, "BOOK": 677.94, "SECTOR": "Healthcare"}


def test_points_are_in_proportion_and_capped():
    assert [points([0, 20, 40], x) for x in (-5, 0, 10, 20, 90)] == [0, 0, 20, 40, 40]
    assert [points([1.5, 0, 30], x) for x in (0, .75, 1.5, 9)] == [30, 15, 0, 0]


def test_parts_add_to_100():
    assert all(sum(x[2] for x in s.values()) == 100 for s in CFG["scores"].values())


def test_momentum_prefers_a_steady_rise():
    steady, jump = momentum(CFG, P, .6, 75, [.2, .2, .11]), momentum(CFG, P, .6, 75, [.01, .5, .05])
    assert steady["score"] > jump["score"] and momentum(CFG, P, 1.5, 90, [.5, .5, .2])["score"] == 100


def test_quality_by_hand():
    q = quality(CFG, DIVIS)
    assert q["roe"] == 18.7 and q["parts"] == [37, 28, 30] and q["score"] == 96
    assert quality(CFG, {**DIVIS, "PE": -40, "ROCE": -7})["score"] == 0 and quality(CFG, {**DIVIS, "PE": -40})["note"] == "Making a loss"


def test_a_big_change_since_the_last_year_is_noted():
    bosch = quality(CFG, {**DIVIS, "PE": 60.9, "PB": 21.9, "ROE": 18.66})
    assert "18.66%" in bosch["note"] and quality(CFG, DIVIS)["note"] == "" and "17.3%" in quality(CFG, {**DIVIS, "PE": 48.3, "PB": 4.54, "ROE": 17.3})["note"]


def test_special_companies():
    bank = quality(CFG, {"PE": 15.6, "PB": 2.17, "ROCE": 5.86, "DEBT": 0, "BOOK": 390.9, "SECTOR": "Financial Services"})
    assert bank["score"] == 70 and bank["debt"] is None and bank["roce"] is None
    assert quality(CFG, {**DIVIS, "BOOK": -4, "PB": -2.5, "PE": 3})["score"] == 0
    for gone in ({"PE": None}, {"PE": 0}, {"PB": None}, {"ROCE": None}, {"DEBT": None}):
        q = quality(CFG, {**DIVIS, **gone})
        assert q["score"] is None and q["note"]


def test_figures_are_kept_for_a_day_and_survive_a_refusal(tmp_path):
    asked = []

    def get(symbols, ids):
        asked.append(list(symbols))
        ids["DIVISLAB"] = "10940"
        for s in symbols:
            if s == "BAD":
                raise RuntimeError("Your Dhan login has expired.")
            yield s, DIVIS
    one = company_scores(CFG, tmp_path, ["DIVISLAB"], get, date(2027, 1, 2))
    assert one["stocks"]["DIVISLAB"]["score"] == 96 and one["error"] is None
    company_scores(CFG, tmp_path, ["DIVISLAB"], get, date(2027, 1, 2))
    assert asked == [["DIVISLAB"]]
    two = company_scores(CFG, tmp_path, ["BAD", "DIVISLAB"], get, date(2027, 1, 3))
    assert asked[-1] == ["BAD", "DIVISLAB"] and two["error"] == "Your Dhan login has expired."
    assert two["stocks"]["DIVISLAB"]["day"] == "2027-01-02" and "BAD" not in two["stocks"]
    assert set(json.loads((tmp_path / "company_info.json").read_text())) == {"ids", "stocks"}
