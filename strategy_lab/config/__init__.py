from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent
ROOT = CONFIG_DIR.parent.parent


def load_settings() -> dict:
    return yaml.safe_load((CONFIG_DIR / "settings.yaml").read_text())


def load_strategy_config(strategy_id: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / f"{strategy_id}.yaml").read_text())


def root_path(rel: str) -> Path:
    return ROOT / rel
