"""Step 1 FMS stock-selection research harness (isolated from production src/)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "logs" / "fms_lab"
DEFAULT_PANEL_PATH = DEFAULT_OUTPUT_DIR / "research_panel.parquet"
DEFAULT_PANEL_META_PATH = DEFAULT_OUTPUT_DIR / "research_panel_meta.json"
DEFAULT_FX_CACHE_PATH = DEFAULT_OUTPUT_DIR / "fx_cache.parquet"

PANEL_START_DATE = "2018-01-01"
TRAIN_START = "2018-01-01"
TRAIN_END = "2020-12-31"
VAL_START = "2021-01-01"
VAL_END = "2022-12-31"
TEST_START = "2023-01-01"

FORWARD_HORIZON_BUFFER_BDAYS = 65
HARD_STOP_MULT = 0.88
SUSTAINED_GAIN_MIN_RET = 0.10
