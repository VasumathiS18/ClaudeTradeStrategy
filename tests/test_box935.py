"""Hand-checked days for the 09:35 box strategy, its data loading, its report and its local server."""
import json
import re
import threading
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest

from strategy_lab.box935 import check_params, load_config
from strategy_lab.box935 import data as M
from strategy_lab.box935 import report as R
from strategy_lab.box935.engine import clock, hm, rsi, rsi_readings, simulate
from strategy_lab.box935.serve import Handler, Server

CFG, DAY = load_config(), "2026-01-05"
UP, DOWN = 26020, 25980                                    # closes above / below the 25990-26010 box used here


def bars(start, moves=(), wicks=()):
    """375 flat 1-min bars in paise: price `start`, then each (minute, price); wicks = (minute, high, low)."""
    a = np.full((375, 4), round(start * 100), dtype=np.int32)
    for t, x in moves:
        a[t:] = round(x * 100)
    for t, h, l in wicks:
        a[t, 1:3] = round(h * 100), round(l * 100)
    return a


def market(moves, ce=None, pe=None, rsi=(), wicks=()):
    """One day: box 25990-26010, NIFTY at 26000 until it `moves`; CE 25950 and PE 26050 are the ITM1 options of a break."""
    spot = bars(26000, moves, [(20, 26010, 25990), *wicks])
    opts = {("CE", 25950): bars(100) if ce is None else ce, ("PE", 26050): bars(100) if pe is None else pe}
    m = M.Market([DAY], ["2026-01-06"], spot[None], [(DAY, np.arange(375), spot[:, 3])], {}, lambda y: {DAY: (opts, {})})
    m.rsi[15, 14] = {DAY: [(0, 50.0), *rsi]}
    return m


def params(**given):
    p, bad = check_params(CFG, given)
    assert not bad
    return p


def trades(m, **given):
    return simulate(m, params(**given))["trades"]


def brief(ts):
    return [(t["side"], t["strike"], clock(t["t_in"]), clock(t["t_out"]), t["raw_out"] / 100, t["why"]) for t in ts]


# ---------------------------------------------------------------- entries
def test_buys_itm1_at_the_minute_after_the_close_outside_the_box():
    # a wick above the box at 09:46 is no signal; the 09:48-09:51 candle closes above it
    t, = trades(market([(35, UP)], wicks=[(31, 26060, 26000)]))
    assert (t["box_hi"], t["box_lo"], t["sig_close"]) == (2601000, 2599000, 2602000)
    assert (t["side"], t["strike"], clock(t["t_in"]), t["raw_in"], t["buy"]) == ("CE", 25950, "09:51", 10000, 10050)
    assert brief(trades(market([(35, DOWN)])))[0][:3] == ("PE", 26050, "09:51")
    assert trades(market([(35, 26010)])) == []             # a close on the box edge is not outside
    assert trades(market([(35, UP)]), buffer_pts=10) == []


def test_profit_after_costs():
    t, = trades(market([(35, UP)], ce=bars(100, [(96, 103)])))
    assert (t["gross"], t["costs"], t["net"]) == (3 * 65, 2 * 0.5 * 65 + 85, 195 - 150)


def test_reentry_rules():
    stays_up = market([(35, UP)])
    assert [x[2] for x in brief(trades(stays_up))] == ["09:51"]                                  # same side: fresh break needed
    assert [x[2] for x in brief(trades(stays_up, reentry="any"))] == ["09:51", "10:51", "11:51"]  # and three trades a day at most
    turned = market([(35, UP), (60, DOWN)])                # broke down while the CE was still held
    assert [x[:3] for x in brief(trades(turned))] == [("CE", 25950, "09:51"), ("PE", 26050, "10:51")]
    assert len(trades(turned, reentry="fresh")) == 1
    assert len(trades(turned, sides="PE")) == 1
    again = market([(35, UP), (100, 26000), (110, UP)])    # back in the box, then a fresh break
    assert [x[2] for x in brief(trades(again))] == ["09:51", "11:06"]


def test_last_entry_and_expiry_filter():
    assert [x[2] for x in brief(trades(market([(329, UP)])))] == ["14:45"]
    assert trades(market([(332, UP)])) == []
    assert trades(market([(35, UP)]), expiry_day="only") == []
    assert trades(market([(35, UP)]), box_min_pts=21) == [] and trades(market([(35, UP)]), box_max_pts=19) == []


# ---------------------------------------------------------------- exits (bought at 100.50 with slippage, so +5% = 105.55)
@pytest.mark.parametrize("price, out", [(99, ("10:51", 99, "CHECK")), (105.55, ("10:51", 105.55, "CHECK")), (105.60, ("15:15", 105.60, "TIME"))])
def test_check_after_the_hold(price, out):
    assert brief(trades(market([(35, UP)], ce=bars(100, [(40, 60), (96, price)]))))[0][3:] == out   # the fall to 60 in the hold changes nothing


def test_late_entries_hold_15_minutes():
    assert brief(trades(market([(284, UP)])))[0][2:4] == ("14:00", "14:15")
    assert brief(trades(market([(281, UP)])))[0][2:4] == ("13:57", "14:57")


def test_profit_falls_back():
    touched, gapped = bars(100, [(96, 120)], [(120, 120, 105)]), bars(100, [(96, 120), (120, 104)])
    assert brief(trades(market([(35, UP)], ce=touched)))[0][3:] == ("11:15", 105.55, "FALLBACK")
    assert brief(trades(market([(35, UP)], ce=gapped)))[0][3:] == ("11:15", 104, "FALLBACK")
    assert brief(trades(market([(35, UP)], ce=touched), fallback_pct=None))[0][3:] == ("15:15", 120, "TIME")


@pytest.mark.parametrize("move, readings, out", [
    (UP, [(90, 66.0), (105, 70.0), (120, 64.9)], ("11:15", "RSI")),       # the last closed candle at the check counts
    (UP, [(60, 70.0), (90, 64.0), (105, 64.5)], ("15:15", "TIME")),       # above 65 only during the hold does not
    (UP, [(90, 66.0), (96, 64.0)], ("15:15", "TIME")),                    # nor does 66 when a newer candle closes right at the check
    (UP, [(90, 60.0), (105, 65.0), (120, 65.0)], ("15:15", "TIME")),      # never closed below 65 again
    (DOWN, [(90, 34.0), (105, 36.0)], ("11:00", "RSI")),
    (DOWN, [(90, 36.0), (105, 34.0), (120, 35.5)], ("11:15", "RSI")),
])
def test_rsi_exit(move, readings, out):
    high = bars(100, [(96, 120)])
    t = brief(trades(market([(35, move)], ce=high, pe=high, rsi=readings)))[0]
    assert (t[3], t[5]) == out


def test_stop_and_target():
    both = market([(35, UP)], ce=bars(100, wicks=[(50, 111, 90)]))
    assert brief(trades(both, sl_pct=10, tp_pct=10))[0][3:] == ("10:05", 90.45, "SL")            # both in one minute: the stop counts
    assert brief(trades(both, tp_pct=10))[0][3:] == ("10:05", 110.55, "TP")
    assert brief(trades(market([(35, UP)], ce=bars(100, [(50, 80)])), sl_pct=10))[0][3:] == ("10:05", 80, "SL")


def test_rsi_is_wilder_and_runs_across_days():
    c = [100]
    for k in range(14):
        c.append(c[-1] + (1 if k % 2 == 0 else -1))
    v = rsi([*c, c[-1] + 2], 14)
    assert v[13] is None and v[14] == pytest.approx(50) and v[15] == pytest.approx(100 - 100 / (1 + 8.5 / 6.5))
    flat = bars(1)[:, 3]
    m = M.Market([], [], None, [("d1", np.arange(375), flat), ("d2", np.arange(60), flat[:60])], {}, None)
    got = rsi_readings(m, 15, 14)
    assert [t for t, _ in got["d1"]][:3] == [0, 15, 30] and got["d1"][-1][0] == 375
    assert got["d2"][0] == (0, got["d1"][-1][1]) and [t for t, _ in got["d2"]] == [0, 15, 30, 45, 60]


# ---------------------------------------------------------------- parameters
@pytest.mark.parametrize("given, field", [
    ({"from": "2026-02-30"}, "from"), ({"from": "2026-05-01", "to": "2026-04-01"}, "from"), ({"wait_min": "1e999"}, "wait_min"), ({"wait_min": "nan"}, "wait_min"),
    ({"wait_min": 2.5}, "wait_min"), ({"max_trades": 0}, "max_trades"), ({"wait_min": ""}, "wait_min"), ({"box_start": "9:35"}, "box_start"), ({"sides": "x"}, "sides"),
    ({"box_minutes": 120, "box_start": "13:00"}, "last_entry"), ({"square_off": "14:45"}, "square_off"), ({"fallback_pct": 6}, "fallback_pct"),
    ({"ce_exit": 66}, "ce_exit"), ({"pe_exit": 34}, "pe_exit"), ({"box_min_pts": 50, "box_max_pts": 40}, "box_max_pts")])
def test_bad_parameters_are_named(given, field):
    assert field in check_params(CFG, given)[1]


def test_parameters_from_the_form_and_the_command_line():
    p = params(wait_min="45", strike_itm="-1", fallback_pct="", sl_pct="12.5")
    assert (p["wait_min"], p["strike_itm"], p["fallback_pct"], p["sl_pct"], p["check_pct"]) == (45, -1, None, 12.5, 5)
    assert load_config(["last_entry=14:30", "fallback_pct=null"])["params"]["last_entry"] == "14:30"
    with pytest.raises(ValueError, match="wait_mins"):
        load_config(["wait_mins=5"])


# ---------------------------------------------------------------- data
def test_far_strike_is_intrinsic_plus_last_time_value():
    a, other = bars(130), bars(50)
    a[100:] = 0                                            # the strike leaves the stored band at minute 100
    est = M.far_strikes(bars(26100, [(200, 26200)]), {("CE", 26000): a, ("CE", 26100): other})
    assert a[99:101, 3].tolist() == [13000, 13000] and a[200, 3] == 23000
    assert est == {("CE", 26000): set(range(100, 375))}


def test_load_reads_the_parquet_files_and_leaves_out_broken_days(tmp_path):
    days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    spot, minutes = [], {d: pd.date_range(f"{d} 09:15", periods=375, freq="1min") for d in days}
    for d, n in zip(days, (375, 375, 60)):                 # a good day with one lost minute, a stuck feed, a short session
        px = 26000 + np.arange(n) % 7
        if d == days[1]:
            px[100:130] = 26000
        spot.append(pd.DataFrame({k: px.astype(float) for k in M.OHLC}, index=minutes[d][:n]))
    spot[0] = spot[0].drop(minutes[days[0]][50])
    pd.concat(spot).to_parquet(tmp_path / "NIFTY_1min.parquet")
    pd.DataFrame({k: 26000.0 for k in M.OHLC}, index=pd.DatetimeIndex(days, name="date")).to_parquet(tmp_path / "NIFTY_daily.parquet")
    o = pd.DataFrame({"ts": minutes[days[0]], "opt": "CE", "strike": 26000.0, **{k: 100.0 for k in M.OHLC}})
    wrong = o.iloc[[5]].assign(**{k: 60.0 for k in M.OHLC})                                     # the same minute again, at another strike's price
    (tmp_path / "options_merged").mkdir()
    pd.concat([wrong, o]).astype({"opt": "category"}).to_parquet(tmp_path / "options_merged" / "NIFTY_2026.parquet")
    cfg = load_config()
    cfg["data"]["raw_dir"] = str(tmp_path)
    m = M.load(cfg)
    assert m.dates == days[:1] and list(m.left_out) == days[1:] and m.expiry == ["2026-01-06"]
    assert m.spot[0][50].tolist() == [m.spot[0][49, 3]] * 4
    got = m.options(0)[0]["CE", 26000]
    assert (got[:, 3] == 10000).all()
    assert [d for d, *_ in m.rsi_days] == days


# ---------------------------------------------------------------- report and server
EXITS = {
    "LOSS": (dict(ce=bars(100, [(96, 90)])), {}), "SMALL": (dict(ce=bars(100, [(96, 103)])), {}), "TIME": (dict(ce=bars(100, [(96, 120)])), {}),
    "FALLBACK": (dict(ce=bars(100, [(96, 120), (130, 101)])), {}), "RSI": (dict(ce=bars(100, [(96, 120)]), rsi=[(90, 66.0), (105, 60.0)]), {}),
    "SL": (dict(ce=bars(100, [(50, 80)])), {"sl_pct": 10}), "TP": (dict(ce=bars(100, [(50, 130)])), {"tp_pct": 10})}


@pytest.mark.parametrize("why", EXITS)
def test_every_exit_is_explained(why):
    data, given = EXITS[why]
    m, p = market([(35, UP)], **data), params(**given)
    run = R.run_payload(m, p)
    t, day = run["trades"][0], R.day_payload(m, p, DAY)["trades"][1]
    assert t["why"] == why and why in run["rules"] and why in run["reasons"]
    assert clock(t["t_out"]) in t["cond"] or why == "TIME"
    assert [s[2] for s in day["steps"]].count("exit") == 1
    assert clock(t["t_out"]) in next(s for s in day["steps"] if s[2] == "exit")[1]


def test_condition_in_words():
    t = R.run_payload(market([(35, UP)], ce=bars(100, [(96, 90)])), params())["trades"][0]
    assert t["cond"] == "At 10:51, 60 min after buying, the option was at 90.00, \u221210.4% on the buy price of 100.50. It had to be above 105.55 (+5%) to stay in."


def test_saved_copy_holds_the_whole_run(tmp_path):
    m, p = market([(35, UP)]), params()
    run = R.run_payload(m, p)
    html = R.page(R.boot(CFG, m, run=run, days={DAY: R.day_payload(m, p, DAY)}, csv=R.csv_text(run)))
    boot = json.loads(re.search(r"const BOOT = (.*);\n", html)[1])
    assert boot["run"]["trades"][0]["net"] == run["trades"][0]["net"] and len(boot["days"][DAY]["spot"]) == 125
    assert html.count("</script>") == 1 and len(boot["csv"].splitlines()) == 2


@pytest.fixture
def server():
    m = market([(35, UP)])
    store = type("Store", (), {"market": lambda self: m})()
    s = Server(("127.0.0.1", 0), type("H", (Handler,), {"store": store, "cfg": CFG}))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()
    s.server_close()


def call(url, body=None, **headers):
    data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, {"Content-Type": "application/json", **headers})) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_server(server):
    status, html = call(server + "/")
    assert status == 200 and "const BOOT = {" in html
    status, out = call(server + "/api/run", {"params": {"from": "2026-01-01", "to": "2026-01-31", "wait_min": "30"}})
    out = json.loads(out)
    assert status == 200 and [clock(t["t_out"]) for t in out["trades"]] == ["10:21"] and out["params"]["wait_min"] == 30
    status, out = call(server + "/api/run", {"params": {"wait_min": "-1"}})
    assert status == 422 and json.loads(out) == {"fields": {"wait_min": "Must be from 0 to 360"}}
    status, out = call(server + "/api/day", {"params": {}, "d": DAY})
    assert status == 200 and len(json.loads(out)["trades"]["1"]["bars"]) == 125
    assert call(server + "/api/csv", {"params": {}})[1].startswith("Trade,Date,")
    assert call(server + "/api/day", {"params": {}, "d": "2026-01-10"})[0] == 400             # not a trading day
    assert call(server + "/api/run", b"{")[0] == 400 and call(server + "/api/other", {"params": {}})[0] == 400
    assert call(server + "/etc")[0] == 404
    assert call(server + "/", Host="evil.example")[0] == 403 and call(server + "/api/run", {"params": {}}, Host="evil.example")[0] == 400


def test_times():
    assert (hm("09:15"), hm("15:15"), clock(0), clock(360)) == (0, 360, "09:15", "15:15")
