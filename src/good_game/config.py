from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_DIR = REPO_ROOT / "research"
CONFIGS_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CLEAN_DATA_DIR = DATA_DIR / "clean"
FEATURES_DATA_DIR = DATA_DIR / "features"
MODELS_DIR = REPO_ROOT / "models"
CHAMPION_DIR = MODELS_DIR / "champion"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
RUNS_DIR = EXPERIMENTS_DIR / "runs"
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

UNIVERSE_CSV = RESEARCH_DIR / "universe.csv"
STRESS_UNIVERSE_CSV = RESEARCH_DIR / "survivorship_stress_universe.csv"
SPLITS_YAML = CONFIGS_DIR / "splits.yaml"
COSTS_YAML = CONFIGS_DIR / "costs_and_taxes.yaml"

BENCHMARK_TICKERS = ["SPY", "NOBL", "XLP", "XLV", "XLU", "TLT", "SHV", "^VIX"]
SIX_STOCK_ANCHOR = ["KO", "PEP", "PG", "JNJ", "WMT", "MCD"]

FRED_SERIES = [
    "DTB3",
    "DGS3MO",
    "DGS10",
    "DGS2",
    "T10Y2Y",
    "T10Y3M",
    "BAA10Y",
    "VIXCLS",
    "USEPUINDXD",
]

PREDECESSOR_SEC_CIKS: dict[str, list[str]] = {
    "XOM": ["0000034088"],
    "MDT": ["0000064670"],
    "DUK": ["0000030371"],
    "XRX": ["0000108772"],
}

SEC_HEADERS = {"User-Agent": "GoodGameQuantResearch research@good-game.local"}


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_splits_config() -> dict[str, Any]:
    return load_yaml(SPLITS_YAML)


def load_costs_config() -> dict[str, Any]:
    return load_yaml(COSTS_YAML)


def load_universe_df(include_stress: bool = False) -> pd.DataFrame:
    prim = pd.read_csv(UNIVERSE_CSV)
    prim["universe_group"] = "primary"
    if not include_stress:
        return prim
    stress = pd.read_csv(STRESS_UNIVERSE_CSV)
    stress["universe_group"] = "stress"
    common_cols = ["ticker", "company", "gics_sector", "peer_cluster", "history_start_verified", "universe_group"]
    combined = pd.concat([prim[common_cols], stress[common_cols]], ignore_index=True)
    return combined


def to_ns_naive_index(idx: pd.Index) -> pd.DatetimeIndex:
    dt_idx = pd.DatetimeIndex(idx)
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_localize(None)
    return dt_idx.as_unit("ns")
