"""
Isolation tests for FMSCalculator — Mock OHLCV + fixture FX, no DataFetcher.
"""

from __future__ import annotations

import pytest

from src.logic.analysis import FMSCalculator
from tests.harness import mock_fx, mock_master_list, mock_storage


@pytest.fixture
def universe_map():
    storage = mock_storage()
    tickers = [t for t in mock_master_list() if t != "TQQQ"]
    data = {}
    for t in tickers:
        df = storage.load_data(t)
        if df is not None and len(df) >= 200:
            data[t] = df
    return data


def test_fms_returns_dataframe(universe_map):
    usdkrw, jpykrw, hkdkrw = mock_fx()
    fms_df = FMSCalculator.calculate_fms(
        universe_map,
        fx_usdkrw=usdkrw,
        fx_jpykrw=jpykrw,
        fx_hkdkrw=hkdkrw,
        reference_tickers=set(),
    )
    assert fms_df is not None
    assert not fms_df.empty
    assert "FMS" in fms_df.columns


def test_tradeability_filter_short_history():
    import pandas as pd

    short = pd.DataFrame(
        {
            "Open": [10.0] * 10,
            "High": [11.0] * 10,
            "Low": [9.0] * 10,
            "Close": [10.0] * 10,
            "Volume": [1_000_000] * 10,
        }
    )
    assert FMSCalculator.calculate_tradeability_filters(short) is True
