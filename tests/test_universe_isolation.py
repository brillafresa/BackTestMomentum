"""
Isolation tests for UniverseSimulator — Mock StorageManager, no DataFetcher.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.logic.universe import UniverseSimulator
from tests.harness import mock_master_list, mock_storage


@pytest.fixture
def sim():
    return UniverseSimulator(mock_storage())


def test_leveraged_ticker_excluded_statically(sim):
    assert sim.is_leveraged_or_inverse("TQQQ") is True
    assert sim.is_leveraged_or_inverse("MOCKA") is False


def test_valid_universe_uses_mock_ohlcv(sim):
    master = mock_master_list()
    sample = mock_storage().load_data("MOCKA")
    assert sample is not None
    date = pd.Timestamp(sample.index[-1])
    valid = sim.get_valid_universe(date, master)
    assert "TQQQ" not in valid
    # Rising mock US names should pass screens; KR bypass Finviz-style filters
    assert any(t.endswith((".KS", ".KQ")) for t in valid) or any(
        t.startswith("MOCK") for t in valid
    ), f"Expected some mock tickers in valid universe, got {valid}"


def test_perf_half_requires_strictly_positive(sim, tmp_path, monkeypatch):
    """Momentum LOCAL_PERF_HALF_GT: pass only if half return > 0 (not == 0)."""
    import numpy as np
    from src.data.storage import StorageManager

    idx = pd.bdate_range("2023-01-02", periods=220)
    # Flat last 126d ⇒ perf_h == 0 → must fail Half Up gate
    closes = np.concatenate(
        [np.linspace(20.0, 50.0, 220 - 126), np.full(126, 50.0)]
    )
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.full(220, 500_000),
        },
        index=idx,
    )
    ohlcv = tmp_path / "ohlcv"
    ohlcv.mkdir()
    df.to_parquet(ohlcv / "FLATHALF.parquet")
    storage = StorageManager(data_dir=str(ohlcv))
    sim2 = UniverseSimulator(storage)
    valid = sim2.get_valid_universe(pd.Timestamp(idx[-1]), ["FLATHALF"])
    assert "FLATHALF" not in valid
