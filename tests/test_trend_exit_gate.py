"""
Harness: Priority-2 trend exit gate (Momentum FMS exit cut).

ACCUMULATING → LIQUIDATING when finite FMS < 1.5 (Tradeable ignored; v1.20.0 baseline,
0.75 in v1.17.0–v1.19.0).

How to run
----------
From repo root::

    python -m pytest tests/test_trend_exit_gate.py -q
"""

from __future__ import annotations

from typing import List

import pandas as pd

from src.logic.strategy import Position, PositionStatus, StrategyEngine


def _ohlcv(closes: List[float], start: str = "2024-01-02") -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(closes))
    open_ = [closes[0]] + closes[:-1]
    return pd.DataFrame(
        {
            "Open": open_,
            "High": [c * 1.01 for c in closes],
            "Low": [c * 0.99 for c in closes],
            "Close": closes,
            "Adj Close": closes,
            "Volume": [1_000_000] * len(closes),
        },
        index=idx,
    )


def _accum(ticker: str, avg_price: float = 50.0) -> Position:
    """avg_price low enough that hard/trailing stops do not fire on mild dips."""
    return Position(
        ticker,
        shares=10,
        avg_price=avg_price,
        total_invested=avg_price * 10,
        highest_3d_median=avg_price,
        status=PositionStatus.ACCUMULATING,
    )


def _run(fms_val: float) -> Position:
    engine = StrategyEngine(max_positions=100)
    df = _ohlcv([100.0] * 60)
    day = df.index[-1]
    pos = _accum("T")
    fms = pd.DataFrame({"FMS": [fms_val]}, index=["T"])
    engine.get_orders(day, {"T": pos}, fms, {"T": df}, cash_balance=1e9)
    return pos


def test_trend_exit_when_fms_below_1_5():
    from src.logic.strategy import LIQ_REASON_TREND_EXIT

    pos = _run(1.0)
    assert pos.status == PositionStatus.LIQUIDATING
    assert pos.newly_liquidating is True
    assert pos.liquidation_reason == LIQ_REASON_TREND_EXIT


def test_no_trend_exit_at_exit_cut_boundary():
    """FMS == 1.5 stays ACCUM (exclusive exit: FMS < 1.5)."""
    pos = _run(1.5)
    assert pos.status == PositionStatus.ACCUMULATING


def test_no_trend_exit_when_fms_above_cut():
    pos = _run(5.0)
    assert pos.status == PositionStatus.ACCUMULATING


def test_meets_trend_exit_gate_helper():
    engine = StrategyEngine()
    fms_exit = pd.DataFrame({"FMS": [1.0]}, index=["T"])
    fms_hold = pd.DataFrame({"FMS": [1.5]}, index=["T"])
    fms_ok = pd.DataFrame({"FMS": [8.0]}, index=["T"])
    assert engine.meets_trend_exit_gate("T", fms_exit)
    assert not engine.meets_trend_exit_gate("T", fms_hold)
    assert not engine.meets_trend_exit_gate("T", fms_ok)
    assert not engine.meets_trend_exit_gate("MISSING", fms_ok)
