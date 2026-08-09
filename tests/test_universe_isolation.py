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
