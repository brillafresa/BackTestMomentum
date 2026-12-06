"""Universe minimum-history policy (v1.16.1) — Mock parquet only, no DataFetcher.

Purpose:
    Momentum has no 200-bar rule for KR/HK/JP: FMS needs only 63 bars
    (``MIN_FMS_BARS``). The old BackTest-only ``current_idx < 200`` gate delayed
    KR/HK/JP eligibility by ~137 sessions. US names still need ~200 bars because
    the Finviz SMA200 screen is mirrored locally.

How to run:
    python -m pytest tests/test_universe_min_bars.py -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.storage import StorageManager
from src.logic.universe import MIN_BARS_BYPASS_MARKETS, UniverseSimulator


def _write(ohlcv: Path, ticker: str, n: int, *, price: float, volume: float) -> pd.Timestamp:
    idx = pd.bdate_range("2023-01-02", periods=n)
    closes = np.linspace(price * 0.5, price, n)
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.full(n, volume),
        },
        index=idx,
    )
    df.to_parquet(ohlcv / f"{ticker}.parquet")
    return pd.Timestamp(idx[-1])


@pytest.fixture
def ohlcv(tmp_path: Path) -> Path:
    d = tmp_path / "ohlcv"
    d.mkdir()
    return d


def _sim(ohlcv: Path) -> UniverseSimulator:
    return UniverseSimulator(StorageManager(data_dir=str(ohlcv)))


def test_min_bars_constant_matches_fms_minimum() -> None:
    assert MIN_BARS_BYPASS_MARKETS == 63


@pytest.mark.parametrize("ticker", ["005930.KS", "035720.KQ", "0700.HK", "7203.T"])
def test_non_us_eligible_at_63_bars(ohlcv: Path, ticker: str) -> None:
    end = _write(ohlcv, ticker, 63, price=5.0, volume=1_000)
    assert ticker in _sim(ohlcv).get_valid_universe(end, [ticker])


@pytest.mark.parametrize("ticker", ["005930.KS", "035720.KQ", "0700.HK", "7203.T"])
def test_non_us_excluded_below_63_bars(ohlcv: Path, ticker: str) -> None:
    end = _write(ohlcv, ticker, 62, price=5.0, volume=1_000)
    assert ticker not in _sim(ohlcv).get_valid_universe(end, [ticker])


def test_us_still_needs_sma200_history(ohlcv: Path) -> None:
    end = _write(ohlcv, "USSHORT", 150, price=50.0, volume=500_000)
    assert "USSHORT" not in _sim(ohlcv).get_valid_universe(end, ["USSHORT"])


def test_us_eligible_with_full_history(ohlcv: Path) -> None:
    end = _write(ohlcv, "USLONG", 220, price=50.0, volume=500_000)
    assert "USLONG" in _sim(ohlcv).get_valid_universe(end, ["USLONG"])
