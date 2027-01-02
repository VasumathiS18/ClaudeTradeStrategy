"""Two scores from 0 to 100 for the stocks in "Start today". For information only: they never change the ranking, and quality cannot be backtested.

Quality uses today's company figures from Dhan's Company Info API (data calls only, no order calls). What each part is worth is in config.yaml, scores.
"""
import json
import os
import threading
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.dhan.co/v2/data/companyinfo"
MASTER = "https://images.dhan.co/api-data/api-scrip-master.csv"
busy = threading.Lock()


def points(part: list, x: float) -> float:
    """part = [value worth nothing, value worth everything, points]; in between, in proportion."""
    none, full, most = part
    return most * min(max((x - none) / (full - none), 0.0), 1.0)


def momentum(cfg: dict, p: dict, ret: float, rsi: float, steps: list[float]) -> dict:
    """Fractions in. The weakest stretch counts per month, so a steady rise beats one jump."""
    c, near = cfg["scores"]["momentum"], p["near_weeks"] * 7 / 30.44
    weakest = min(s / n for s, n in zip(steps, (p["far_months"] - p["mid_months"], p["mid_months"] - near, near))) * 100
    parts = [points(c["return"], ret * 100), points(c["rsi"], rsi), points(c["weakest_month"], weakest)]
    return {"score": round(sum(parts)), "parts": [round(x) for x in parts], "weakest": round(weakest, 1)}


def quality(cfg: dict, d: dict) -> dict:
    """d: PE, PB, ROE, ROCE, DEBT, BOOK, SECTOR. Return on equity = PB / PE, which is the last four quarters' profit on the newest equity:
    Dhan's own ROE is that of the last full year, before any newer share issue."""
    c, lender = cfg["scores"]["quality"], d["SECTOR"] == "Financial Services"
    out = {"score": None, "parts": None, "roe": None, "roce": d["ROCE"], "debt": None if lender else d["DEBT"], "pe": d["PE"] if (d["PE"] or 0) > 0 else None,
           "sector": d["SECTOR"], "note": ""}
    if d["BOOK"] is not None and d["BOOK"] <= 0:
        return {**out, "score": 0, "note": "It owes more than it owns"}
    if not d["PE"] or not d["PB"]:
        return {**out, "note": "No profit figures"}
    out["roe"] = round(d["PB"] / d["PE"] * 100, 1)
    year = d.get("ROE")
    if year and out["roe"] > 0 and not 2 / 3 < out["roe"] / year < 1.5:
        out["note"] = f"ROE was {year:g}% in the last full year, so profit or equity has changed a lot since. ROCE and debt may be out of date"
    if lender:                                             # debt is a lender's raw material, and return on capital means little for it
        return {**out, "roce": None, "score": round(points(c["roe"], out["roe"]) / c["roe"][2] * 100), "note": "Financial company: return on equity only"}
    if d["ROCE"] is None or d["DEBT"] is None:
        return {**out, "note": "Some figures are missing"}
    parts = [points(c["roe"], out["roe"]), points(c["roce"], d["ROCE"]), 0.0 if out["roe"] < 0 else points(c["debt"], d["DEBT"])]                       # low debt is no merit while it burns its own money
    return {**out, "score": round(sum(parts)), "parts": [round(x) for x in parts], "note": "Making a loss" if out["roe"] < 0 else out["note"]}


def dhan_get(symbols: list[str], ids: dict):
    """Yield (symbol, figures) one call at a time; ids (ticker -> Dhan id) is filled in when a ticker is new."""
    from dotenv import load_dotenv
    from strategy_lab.config import ROOT
    load_dotenv(ROOT / ".env")
    token = os.getenv("DHAN_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("No Dhan login was found on this computer, so the company figures could not be read.")
    if set(symbols) - set(ids):
        try:
            m = pd.read_csv(MASTER, usecols=["SEM_EXM_EXCH_ID", "SEM_SEGMENT", "SEM_SMST_SECURITY_ID", "SEM_TRADING_SYMBOL", "SEM_SERIES"], dtype=str)
        except OSError:
            raise ConnectionError("Dhan's list of stocks could not be downloaded.") from None
        m = m[(m["SEM_EXM_EXCH_ID"] == "NSE") & (m["SEM_SEGMENT"] == "E") & m["SEM_SERIES"].isin(["EQ", "BE"])]
        ids.update(zip(m["SEM_TRADING_SYMBOL"], m["SEM_SMST_SECURITY_ID"]))
    for s in symbols:
        if s not in ids:
            continue
        body = {"securityId": ids[s], "exchangeSegment": "NSE_EQ", "instrument": "EQUITY", "metrics": ["CO", "RATIOS"]}
        try:
            r = requests.post(URL, json=body, headers={"access-token": token}, timeout=20)
        except requests.RequestException:                  # the original error is dropped: it can carry the request
            raise ConnectionError("Dhan could not be reached. Check the internet connection.") from None
        if r.status_code in (401, 403):
            raise RuntimeError("Your Dhan login has expired. Run the \"Dhan Token Refresh\" task in Windows Task Scheduler, then close the black window and open start_momentum.cmd again.")
        if r.status_code == 429:
            raise RuntimeError("Dhan asked for fewer requests. Try again in a few minutes.")
        if r.status_code == 200:
            x = r.json().get("data") or {}
            co, ra = x.get("CO") or {}, x.get("RATIOS") or {}
            yield s, {"PE": ra.get("PE_RATIO"), "PB": ra.get("PB_RATIO"), "ROE": ra.get("ROE"), "ROCE": ra.get("ROCE"), "DEBT": ra.get("DEBT_TO_EQUITY"), "BOOK": co.get("BOOK_VALUE"),
                      "SECTOR": co.get("SECTOR")}
        elif r.status_code >= 500:
            raise ConnectionError("Dhan's company figures are not available right now. Try again later.")
        time.sleep(0.4)


def company_scores(cfg: dict, folder: Path, symbols: list[str], get=dhan_get, today: date | None = None) -> dict:
    """{"stocks": {ticker: score and figures}, "error": why some are missing or old}. Figures are kept for the day, and older ones are shown if Dhan refuses."""
    now, f, error = str(today or date.today()), Path(folder) / "company_info.json", None
    with busy:
        saved = json.loads(f.read_text()) if f.exists() else {"ids": {}, "stocks": {}}
        want = [s for s in symbols if saved["stocks"].get(s, {}).get("day") != now or "ROE" not in saved["stocks"][s]]
        try:
            for s, d in get(want, saved["ids"]) if want else ():
                saved["stocks"][s] = {**d, "day": now}
        except (RuntimeError, OSError, ValueError) as e:
            error = str(e)
        if want:
            part = f.with_suffix(".tmp")
            part.write_text(json.dumps(saved))
            part.replace(f)
    return {"stocks": {s: {**quality(cfg, saved["stocks"][s]), "day": saved["stocks"][s]["day"]} for s in symbols if s in saved["stocks"]}, "error": error}
