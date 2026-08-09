"""
Shared Mock helpers for isolation harnesses.

Import from tests only. Never used by production ``src.main`` paths.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.storage import StorageManager  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
OHLCV_DIR = FIXTURES / "ohlcv"
UNIVERSE_DIR = FIXTURES / "universe"
FX_DIR = FIXTURES / "fx"


def ensure_fixtures() -> None:
    """Generate fixtures if missing (no network)."""
    marker = FIXTURES / ".generated"
    hk_csv = UNIVERSE_DIR / "hongkong_universe.csv"
    hk_fx = FX_DIR / "hkdkrw.parquet"
    if marker.exists() and OHLCV_DIR.exists() and hk_csv.exists() and hk_fx.exists():
        return
    from scripts.setup_mock_universe import generate

    generate(force=True)


def mock_storage() -> StorageManager:
    ensure_fixtures()
    return StorageManager(data_dir=str(OHLCV_DIR))


def mock_master_list() -> List[str]:
    ensure_fixtures()
    symbols: List[str] = []
    for name in (
        "screened_universe.csv",
        "korean_universe.csv",
        "hongkong_universe.csv",
    ):
        path = UNIVERSE_DIR / name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        symbols.extend(df["Symbol"].astype(str).tolist())
    return sorted(set(symbols))


def mock_fx() -> Tuple[Optional[pd.Series], Optional[pd.Series], Optional[pd.Series]]:
    """Load fixture FX (USDKRW, JPYKRW, HKDKRW); never calls DataFetcher."""
    ensure_fixtures()
    usd = pd.read_parquet(FX_DIR / "usdkrw.parquet")
    jpy = pd.read_parquet(FX_DIR / "jpykrw.parquet")
    hkd = pd.read_parquet(FX_DIR / "hkdkrw.parquet")
    usdkrw = usd.iloc[:, 0].astype(float)
    jpykrw = jpy.iloc[:, 0].astype(float)
    hkdkrw = hkd.iloc[:, 0].astype(float)
    usdkrw.index = pd.to_datetime(usdkrw.index)
    jpykrw.index = pd.to_datetime(jpykrw.index)
    hkdkrw.index = pd.to_datetime(hkdkrw.index)
    return usdkrw, jpykrw, hkdkrw


def harness_date_window() -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Use the last ~15 business days of fixture history for mini backtests."""
    ensure_fixtures()
    sample = next(OHLCV_DIR.glob("*.parquet"))
    df = pd.read_parquet(sample)
    df.index = pd.to_datetime(df.index)
    end = df.index.max()
    start = df.index[-15]
    return pd.Timestamp(start), pd.Timestamp(end)
