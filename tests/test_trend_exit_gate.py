"""
Harness: Priority-2 trend exit gate.

ACCUMULATING → LIQUIDATING when:
  Day-T close < EMA20 AND last 5 closes (incl. Day T) each < SMA20 (as-of that day).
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


def _flat_then_tail(n: int, base: float, tail: List[float]) -> pd.DataFrame:
    return _ohlcv([base] * (n - len(tail)) + list(tail))


def _accum(ticker: str, avg_price: float = 50.0) -> Position:
    """avg_price low enough that hard/trailing stops do not fire on test dips."""
    return Position(
        ticker,
        shares=10,
        avg_price=avg_price,
        total_invested=avg_price * 10,
        highest_3d_median=avg_price,
        status=PositionStatus.ACCUMULATING,
    )


def _run(df: pd.DataFrame) -> Position:
    engine = StrategyEngine(max_positions=100)
    day = df.index[-1]
    pos = _accum("T")
    fms = pd.DataFrame({"FMS": [1.0]}, index=["T"])
    engine.get_orders(day, {"T": pos}, fms, {"T": df}, cash_balance=1e9)
    return pos


def test_trend_exit_when_below_ema20_and_five_closes_under_sma20():
    pos = _run(_flat_then_tail(60, 100.0, [70.0, 68.0, 66.0, 64.0, 62.0]))
    assert pos.status == PositionStatus.LIQUIDATING
    assert pos.newly_liquidating is True


def test_no_trend_exit_when_only_four_of_five_closes_under_sma20():
    """Need all 5 closes < SMA20 — four is not enough."""
    pos = _run(_flat_then_tail(60, 100.0, [100.0, 70.0, 68.0, 66.0, 64.0]))
    assert pos.status == PositionStatus.ACCUMULATING


def test_no_trend_exit_when_close_not_below_ema20():
    pos = _run(_flat_then_tail(60, 100.0, [100.0, 100.0, 100.0, 100.0, 100.0]))
    assert pos.status == PositionStatus.ACCUMULATING


def test_meets_trend_exit_gate_helper():
    engine = StrategyEngine()
    assert engine.meets_trend_exit_gate(
        _flat_then_tail(60, 100.0, [70.0, 68.0, 66.0, 64.0, 62.0])
    )
    assert not engine.meets_trend_exit_gate(
        _flat_then_tail(60, 100.0, [100.0, 70.0, 68.0, 66.0, 64.0])
    )
    assert not engine.meets_trend_exit_gate(
        _flat_then_tail(60, 100.0, [100.0, 100.0, 100.0, 100.0, 100.0])
    )
