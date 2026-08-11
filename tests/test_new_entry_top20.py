"""
Harness: new-entry pool is top-20 FMS among non-ACCUMULATING names
(not global top-50 of the full universe).
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from src.logic.strategy import Position, PositionStatus, SignalType, StrategyEngine


def _ohlcv(n: int = 60, close: float = 50.0) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-02", periods=n)
    return pd.DataFrame(
        {
            "Open": [close] * n,
            "High": [close * 1.01] * n,
            "Low": [close * 0.99] * n,
            "Close": [close] * n,
            "Adj Close": [close] * n,
            "Volume": [1_000_000] * n,
        },
        index=idx,
    )


def _fms(scores: Dict[str, float]) -> pd.DataFrame:
    return (
        pd.DataFrame({"FMS": scores})
        .sort_values("FMS", ascending=False)
    )


def test_new_entry_limited_to_top20_non_accumulating():
    """Rank 21 among non-ACCUMULATING must not start; ranks 1..20 may."""
    scores = {f"T{i:02d}": float(100 - i) for i in range(1, 31)}  # T01 best .. T30 worst
    fms = _fms(scores)
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    engine = StrategyEngine(max_positions=100)
    orders = engine.get_orders(day, {}, fms, data_map, cash_balance=1e12)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "T01" in buy_tickers
    assert "T20" in buy_tickers
    assert "T21" not in buy_tickers
    assert "T30" not in buy_tickers


def test_new_entry_skips_already_accumulating_when_picking_top20():
    """ACCUMULATING names are excluded from the candidate pool before top-20 cut."""
    scores = {f"T{i:02d}": float(100 - i) for i in range(1, 30)}
    fms = _fms(scores)
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    positions = {
        f"T{i:02d}": Position(
            f"T{i:02d}",
            shares=10,
            avg_price=40.0,
            total_invested=400.0,
            highest_5d_ma=40.0,
            status=PositionStatus.ACCUMULATING,
        )
        for i in range(1, 6)
    }
    engine = StrategyEngine(max_positions=100)
    orders = engine.get_orders(day, positions, fms, data_map, cash_balance=1e12)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    # Pool = T06..T29; top20 = T06..T25 → T06 enters, T26+ must not as new entry
    assert "T06" in buy_tickers
    assert "T25" in buy_tickers
    assert "T26" not in buy_tickers
    assert "T29" not in buy_tickers


def test_liquidating_in_top20_non_accum_can_restart_accumulating():
    """Non-ACCUMULATING includes LIQUIDATING; high-FMS liq may 편입 시작."""
    scores = {"LIQ": 50.0, "NEW": 40.0, "WEAK": 1.0}
    fms = _fms(scores)
    data_map = {t: _ohlcv(close=50.0) for t in scores}
    day = next(iter(data_map.values())).index[-1]
    positions = {
        "LIQ": Position(
            "LIQ",
            shares=10,
            avg_price=40.0,
            total_invested=400.0,
            highest_5d_ma=40.0,
            status=PositionStatus.LIQUIDATING,
            liquidation_start_shares=10,
            liquidation_start_total_val=500_000.0,
        )
    }
    engine = StrategyEngine(max_positions=100)
    engine.get_orders(day, positions, fms, data_map, cash_balance=1e12)
    assert positions["LIQ"].status == PositionStatus.ACCUMULATING
