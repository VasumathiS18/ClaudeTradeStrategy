"""Charges for NSE index options with dated rates (config costs.rates)."""
import pandas as pd


def rates_on(cfg: dict, day) -> dict:
    row = None
    for r in cfg["costs"]["rates"]:
        if pd.Timestamp(day) >= pd.Timestamp(r["from"]):
            row = r
    return row


def leg_charges(cfg: dict, day, buy_px: float, sell_px: float, qty: int) -> dict:
    """Charges for one round trip of one leg (one buy order + one sell order of `qty` units)."""
    c, r = cfg["costs"], rates_on(cfg, day)
    buy_t, sell_t = buy_px * qty, sell_px * qty
    brokerage = 2 * c["brokerage_per_order"]
    stt = r["stt_sell_pct"] * sell_t
    exch = r["exch_pct"] * (buy_t + sell_t)
    sebi = c["sebi_pct"] * (buy_t + sell_t)
    stamp = c["stamp_buy_pct"] * buy_t
    gst = c["gst_pct"] * (brokerage + exch + sebi)
    return {"brokerage": brokerage, "stt": stt, "exch": exch, "sebi": sebi, "stamp": stamp, "gst": gst,
            "total": brokerage + stt + exch + sebi + stamp + gst}
