from pathlib import Path
import yaml
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "universe.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_instruments_df(cfg: dict) -> pd.DataFrame:
    rows = []
    for sector, items in cfg["instruments"].items():
        for item in items:
            rows.append({
                "ric": item["ric"],
                "name": item["name"],
                "sector": sector,
                "tick_size": float(item["tick_size"]),
                "slippage_ticks": float(item["slippage_ticks"]),
                "commission_usd": float(item["commission_usd"]),
                "point_value": float(item["point_value"]),
                "currency": str(item["currency"]),
            })
    return pd.DataFrame(rows)


def get_valid_feature_horizons(cfg: dict) -> dict[str, list[int]]:
    all_horizons = cfg["model"]["horizons"]
    valid = {}
    for feat_name, meta in cfg["model"]["features"].items():
        valid[feat_name] = [m for m in all_horizons if m < meta["period_days"]]
    return valid