"""Momentum swing strategy on the NIFTY 500 as it stood on each date. Start the page: python -m strategy_lab.momentum500.serve"""
import math
from datetime import date
from pathlib import Path

import yaml

CONFIG = Path(__file__).with_name("config.yaml")


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def fields(cfg: dict) -> list[dict]:
    return [f for g in cfg["fields"] for f in g["items"]]


def defaults(cfg: dict) -> dict:
    return check_params(cfg, {})[0]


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
    if p["from"] > p["to"]:
        bad["from"] = "Must be on or before the To date"
    if p["far_months"] <= p["mid_months"]:
        bad["far_months"] = "Must be earlier than the second stretch"
    if p["near_weeks"] * 7 >= p["mid_months"] * 28:
        bad["near_weeks"] = "Must be later than the second stretch"
    return p, bad


def _clean(f: dict, v):
    if f["type"] == "choice":
        for value, _ in f["choices"]:
            if str(value) == str(v):
                return value
        raise ValueError("Pick one of the options")
    if f["type"] == "date":
        try:
            return date.fromisoformat(str(v)).isoformat()
        except ValueError:
            raise ValueError("Enter a date") from None
    try:
        v = float(v)
    except ValueError:
        v = math.nan
    if not math.isfinite(v):
        raise ValueError("Enter a number")
    if f["type"] == "int" and v != int(v):
        raise ValueError("Enter a whole number")
    if not f["min"] <= v <= f["max"]:
        raise ValueError(f"Must be from {f['min']} to {f['max']}")
    return int(v) if v == int(v) else v
