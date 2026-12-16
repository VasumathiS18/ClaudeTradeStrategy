"""Check the user's hand-marked Darvas examples (config/darvas_examples.yaml) against the detector.

    python -m strategy_lab.check_darvas_examples
For every example and every box setting in config/darvas.yaml: does the detector give the same
side within +-6 min of the marked breakout? Then, for the reference setting, the box features,
which filters pass, and the option trade on real premiums (needs that day's option panel).
Also measures the box exactly as the user drew it, to show why a missed example was missed.
"""
import itertools

import numpy as np
import pandas as pd
import yaml

from strategy_lab.config import CONFIG_DIR, load_settings
from strategy_lab.data.fetch import load_intraday
from strategy_lab.data.options_fetch import load_panel
from strategy_lab.engine.darvas import box_features, breakouts, candidates
from strategy_lab.engine.option_trade import size_and_cost
from strategy_lab.indicators.core import rsi
from strategy_lab.regimes.intraday import classify, clean_spot, to_3min

REF = (1.5, 2, 0.5)            # height x ATR, poke, margin x ATR
TOL = pd.Timedelta(minutes=6)


def bars_for(symbol: str, date: pd.Timestamp) -> pd.DataFrame:
    s = load_intraday(symbol, refresh=False)
    if s.index.max() < date + pd.Timedelta(hours=15):
        s = load_intraday(symbol, refresh=True)
    days = pd.DatetimeIndex(sorted(set(s.index.normalize())))
    days = days[(days >= date - pd.Timedelta(days=60)) & (days <= date) & (days.dayofweek < 5)]
    b = to_3min(clean_spot(s, days))
    f = classify(b)
    b = b.assign(atr=f["natr"] * b["close"] / 100, trend_regime=f["trend_regime"],
                 ema=b["close"].ewm(span=20, adjust=False).mean(), rsi=rsi(b["close"], 14),
                 **{f"ema_{n}": b["close"].ewm(span=n, adjust=False).mean() for n in (5, 9, 13, 20, 21, 34, 50)})
    return b.loc[date.strftime("%Y-%m-%d")]


def drawn_box(d: pd.DataFrame, ex: dict, date: pd.Timestamp) -> dict:
    """Features of the box exactly as drawn, breakout = the marked candle."""
    start = d.index - pd.Timedelta(minutes=3)
    j = int(np.flatnonzero(start >= date + pd.Timedelta(ex["box"][0] + ":00"))[0])
    i = int(np.flatnonzero(d.index >= date + pd.Timedelta(ex["brk"] + ":00"))[0])
    o, h, l, c, a = (d[x].to_numpy(float) for x in ("open", "high", "low", "close", "atr"))
    top, bot = np.maximum(o, c)[j:i].max(), np.minimum(o, c)[j:i].min()
    up = ex["side"] == "CE"
    f = box_features(o, h, l, c, a, d["ema"].to_numpy(float), d["rsi"].to_numpy(float), j, i, up)
    beyond = (c[i] - top) if up else (bot - c[i])
    return {"box_bars": i - j, "box_top": top, "box_bot": bot, "box_atr": (top - bot) / a[i - 1],
            "brk_beyond_atr": beyond / a[i - 1], "regime": d["trend_regime"].iloc[i - 1], **f}


def main() -> None:
    cfg = yaml.safe_load(open(CONFIG_DIR / "darvas.yaml", encoding="utf-8"))
    exs = yaml.safe_load(open(CONFIG_DIR / "darvas_examples.yaml", encoding="utf-8"))["examples"]
    p, var = cfg["params"], cfg["variants"]
    if isinstance(p["slippage_pts"], dict):   # option replay below is NIFTY only
        p["slippage_pts"] = p["slippage_pts"]["NIFTY"]
    grid = list(itertools.product(var["height_atr"], var.get("poke", [0]), var.get("margin", [0.0])))
    chg = load_settings()["options"]["charges"]
    feats, trades, found = [], [], []
    for ex in exs:
        date = pd.Timestamp(ex["date"])
        d = bars_for(ex["symbol"], date)
        want = date + pd.Timedelta(ex["brk"] + ":00")
        last = date + pd.Timedelta(p["last_signal"] + ":00")
        hits = {}
        for k, pk, mg in grid:
            r = breakouts(d, k, 1, {**p}, last, pk, mg)
            m = r[(r["opt"] == ex["side"]) & ((r["t_brk"] - want).abs() <= TOL)] if not r.empty else r
            hits[(k, pk, mg)] = m.iloc[0] if len(m) else None
        n_hit = sum(v is not None for v in hits.values())
        ref = hits[REF] if hits[REF] is not None else next((v for v in hits.values() if v is not None), None)
        found.append({"id": ex["id"], "side": ex["side"], "marked": ex["brk"],
                      "settings_found": f"{n_hit}/{len(grid)}", "ref_found": hits[REF] is not None,
                      "signal": None if ref is None else ref["t_brk"].strftime("%H:%M")})
        db = drawn_box(d, ex, date)
        row = {"id": ex["id"], "source": "detector" if ref is not None else "drawn box"}
        src = ref if ref is not None else pd.Series(db)
        for col in ("box_bars", "box_atr", "body_mean_atr", "atr_ratio", "ema_in_box", "ema_cross",
                    "ema_slope_atr", "track_gap_atr", "brk_body_atr", "impulse_atr", "regime"):
            row[col] = src.get(col)
        row["drawn_beyond_atr"] = db["brk_beyond_atr"]
        s = pd.DataFrame([src.to_dict()])
        for fname, expr in var.get("filters", {}).items():
            try:
                row[fname] = bool(s.eval(expr).iloc[0])
            except Exception:
                row[fname] = None
        feats.append(row)

        if ex["symbol"] == "NIFTY" and ref is not None:
            panel = load_panel("NIFTY", f"{date - pd.Timedelta(days=4):%Y-%m-%d}", f"{date:%Y-%m-%d}")
            panel = panel[panel["ts"].dt.normalize() == date] if not panel.empty else panel
            if not panel.empty:
                use = REF if hits[REF] is not None else next(g for g, v in hits.items() if v is not None)
                c = dict(cfg)
                c["variants"] = {**var, "height_atr": [use[0]], "min_touch": [1], "poke": [use[1]],
                                 "margin": [use[2]], "modes": ["ALL"]}
                cand = candidates(d, panel, c)
                cand = cand[cand["t_sig"] == ref["t_brk"]]
                if len(cand):
                    t = size_and_cost(cand, p["capital"], p["lot_size"], chg, p["stop_pct"])
                    for _, x in t.iterrows():
                        trades.append({"id": ex["id"], "exit": x["exit"], "fill": round(x["fill_px"], 2),
                                       "exit_px": round(x["exit_px"], 2), "out": f"{x['reason']} {x['exit_time']:%H:%M}",
                                       "net_rs": round(x["net"]), "R": round(x["R_net"], 2)})

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("\nDetection (same side within 6 min of your breakout candle close)")
    print(pd.DataFrame(found).to_string(index=False))
    print(f"\nFeatures (reference box H{REF[0]} P{REF[1]} M{REF[2]}; 'drawn box' = measured on your box if not detected)")
    print(pd.DataFrame(feats).round(2).to_string(index=False))
    if trades:
        tt = pd.DataFrame(trades)
        print("\nOption trade on real premiums (ITM-1 weekly, Rs 25k, costs included)")
        print(tt.pivot(index="id", columns="exit", values="net_rs").to_string())
        print(tt[tt["exit"].str.startswith("HOLD")][["id", "fill", "exit_px", "out"]].to_string(index=False))


if __name__ == "__main__":
    main()
