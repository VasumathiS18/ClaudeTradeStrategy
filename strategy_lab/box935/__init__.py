"""09:35 box breakout on NIFTY, traded with bought weekly options. Start the interactive report: python -m strategy_lab.box935.serve"""
import math
import re
from datetime import date
from pathlib import Path

import yaml

CONFIG = Path(__file__).with_name("config.yaml")


def load_config(overrides: list[str] | None = None) -> dict:
    """config.yaml plus cfg['params'] = the default of every field, changed by 'name=value' overrides (name= or null switches a rule off)."""
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    given = dict(item.split("=", 1) for item in overrides or [])
    if unknown := set(given) - {f["key"] for f in fields(cfg)}:
        raise ValueError(f"unknown parameters: {', '.join(sorted(unknown))}")
    cfg["params"], bad = check_params(cfg, {k: None if v == "null" else v for k, v in given.items()})
    if bad:
        raise ValueError("; ".join(f"{k}: {v}" for k, v in bad.items()))
    return cfg


def fields(cfg: dict) -> list[dict]:
    return [f for g in cfg["fields"] for f in g["items"]]


def check_params(cfg: dict, given: dict) -> tuple[dict, dict]:
    """(clean parameters, {field: what is wrong}). Missing fields take their default; unknown ones are ignored."""
    p, bad = {}, {}
    for f in fields(cfg):
        k, v = f["key"], given.get(f["key"], f["default"])
        if v is None or v == "":
            p[k] = None
            if not f.get("optional"):
                bad[k] = "Enter a value"
            continue
        try:
            p[k] = _clean(f, v)
        except (ValueError, TypeError) as e:
            p[k], bad[k] = None, str(e)
    if bad:
        return p, bad
    minute = lambda s: int(s[:2]) * 60 + int(s[3:])
    if p["from"] > p["to"]:
        bad["from"] = "Must be on or before the To date"
    if minute(p["box_start"]) + p["box_minutes"] >= minute(p["last_entry"]):
        bad["last_entry"] = "Must be later than the end of the box candle"
    if p["last_entry"] >= p["square_off"]:
        bad["square_off"] = "Must be later than the last entry"
    if p["fallback_pct"] is not None and p["fallback_pct"] > p["check_pct"]:
        bad["fallback_pct"] = "Can't be higher than the profit needed at the check"
    if p["ce_exit"] > p["ce_arm"]:
        bad["ce_exit"] = "Can't be above the level RSI must first reach"
    if p["pe_exit"] < p["pe_arm"]:
        bad["pe_exit"] = "Can't be below the level RSI must first drop to"
    if None not in (p["box_min_pts"], p["box_max_pts"]) and p["box_min_pts"] > p["box_max_pts"]:
        bad["box_max_pts"] = "Can't be smaller than the minimum box"
    return p, bad


def _clean(f: dict, v):
    kind = f["type"]
    if kind == "choice":
        for value, _ in f["choices"]:
            if str(value) == str(v):
                return value
        raise ValueError("Pick one of the options")
    if kind == "date":
        try:
            return date.fromisoformat(str(v)).isoformat()
        except ValueError:
            raise ValueError("Enter a date") from None
    if kind == "time":
        v = str(v)[:5]
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", v):
            raise ValueError("Enter a time like 09:35")
    else:
        try:
            v = float(v)
        except ValueError:
            v = math.nan
        if not math.isfinite(v):
            raise ValueError("Enter a number")
        if kind == "int" and v != int(v):
            raise ValueError("Enter a whole number")
        v = int(v) if v == int(v) else v
    if not f["min"] <= v <= f["max"]:
        raise ValueError(f"Must be from {f['min']} to {f['max']}")
    return v
