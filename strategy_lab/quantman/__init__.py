"""Quantman replica backtest: NIFTY SuperTrend + RSI70 + pivot R1, short PE / long CE with per-leg SLs."""
import copy
from pathlib import Path

import yaml

CONFIG = Path(__file__).with_name("config.yaml")


def load_config(overrides: list[str] | None = None, path: str | Path | None = None) -> dict:
    """config.yaml (or `path`, e.g. config_live.yaml) with optional 'a.b.c=value' overrides (values parsed as YAML)."""
    cfg = yaml.safe_load(Path(path or CONFIG).read_text())
    for item in overrides or []:
        key, val = item.split("=", 1)
        node = cfg
        *keys, last = key.split(".")
        for k in keys:
            node = node[k]
        node[last] = yaml.safe_load(val)
    return copy.deepcopy(cfg)
