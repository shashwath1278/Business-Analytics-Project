from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROC = PROJECT_ROOT / "data" / "processed"
ARTIFACTS = PROJECT_ROOT / "artifacts"

RETAIL_XLSX_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
)
RETAIL_FILENAME = "Online Retail.xlsx"

LOOKBACK_START = pd.Timestamp("2010-12-01")
OBSERVATION_POINT_T = pd.Timestamp("2011-09-01")
LOOKBACK_DAYS = int((OBSERVATION_POINT_T - LOOKBACK_START).days)

LABEL_START = OBSERVATION_POINT_T
LABEL_END_INCLUSIVE = pd.Timestamp("2011-11-30")

MOMENTUM_DAYS = 30
BASELINE_GAP_FLOOR_DAYS = 14
BASELINE_GAP_CAP_DAYS = 180

RANDOM_STATE = 42
TOP_K = 500
