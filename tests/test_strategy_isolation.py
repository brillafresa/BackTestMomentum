"""
Isolation tests for StrategyEngine — Mock OHLCV only, no DataFetcher.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.logic.strategy import (
    Position,
    PositionStatus,
    SignalType,
    StrategyEngine,
)
from tests.harness import mock_master_list, mock_storage


@pytest.fixture
def storage():
    return mock_storage()


@pytest.fixture
def data_map(storage):
    tickers = mock_master_list()
    out = {}
    for t in tickers:
        if t == "TQQQ":
            continue
        df = storage.load_data(t)
        if df is not None and len(df) >= 30:
            out[t] = df.iloc[:30]
    return out


def test_hard_stop_emits_sell(storage):
    engine = StrategyEngine()
    ticker = "MOCKA"
    df = storage.load_data(ticker)
    assert df is not None
    # Slice ending on a day where we force avg far above low via position avg
    slice_df = df.iloc[:40].copy()
    day = slice_df.index[-1]
    last_close = float(slice_df["Close"].iloc[-1])
    pos = Position(
        ticker=ticker,
        shares=100,
        avg_price=last_close * 2.0,  # hard stop at 1.86x close >> day_low
        total_invested=last_close * 2.0 * 100,
        highest_3d_median=last_close,
        status=PositionStatus.ACCUMULATING,
    )
    fms = pd.DataFrame({"FMS": [1.0]}, index=[ticker])
    orders = engine.get_orders(day, {ticker: pos}, fms, {ticker: slice_df}, cash_balance=1e9)
    sells = [o for o in orders if o.signal_type == SignalType.SELL and o.reason.startswith("HARD_STOP")]
    assert sells, "Expected HARD_STOP sell when day_low breaches 12% below avg"


def test_get_orders_runs_on_empty_book(data_map):
    engine = StrategyEngine()
    any_ticker = next(iter(data_map))
    day = data_map[any_ticker].index[-1]
    fms = pd.DataFrame({"FMS": [0.5] * len(data_map)}, index=list(data_map.keys()))
    orders = engine.get_orders(day, {}, fms, data_map, cash_balance=300_000_000)
    assert isinstance(orders, list)
