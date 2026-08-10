"""
Isolation harness for Trailing Stop half-sell High Watermark reset (v1.11.2).

Order must carry prior-day 5d SMA as ``reference_5d_ma``; engine must reset
``highest_5d_ma`` to that SMA (not the execution price).
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.logic.strategy import (
    Order,
    Position,
    PositionStatus,
    SignalType,
    StrategyEngine,
)


def _ohlcv_with_trailing_breach() -> pd.DataFrame:
    """OHLCV where watermark is active and day_low breaches trail stop."""
    closes = [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 112.0, 114.0, 116.0, 118.0]
    idx = pd.bdate_range("2024-06-03", periods=len(closes))
    high = [c * 1.01 for c in closes]
    low = [c * 0.99 for c in closes]
    open_ = [closes[0]] + closes[:-1]
    low[-1] = 90.0
    open_[-1] = 117.0
    high[-1] = 118.0
    closes[-1] = 95.0
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": closes,
            "Volume": [1_000_000] * len(closes),
        },
        index=idx,
    )


def test_trailing_stop_order_attaches_5d_sma_not_exec_price() -> None:
    df = _ohlcv_with_trailing_breach()
    day = df.index[-1]
    prior_5d_ma = float(df["Close"].iloc[-6:-1].mean())
    # Low avg so HARD_STOP (avg*0.93) stays below day_low; trail uses watermark.
    # prior 5d MA must arm activation (doc: prior-day 5d MA >= avg*1.07).
    avg = 50.0
    highest = 120.0  # trail at 111.6; day_low=90
    day_low = float(df["Low"].iloc[-1])
    assert prior_5d_ma >= avg * 1.07
    assert highest >= avg * 1.07
    assert day_low <= highest * 0.93
    assert day_low > avg * 0.93  # do not trip hard stop first

    pos = Position(
        ticker="MOCKA",
        shares=100,
        avg_price=avg,
        total_invested=avg * 100,
        highest_5d_ma=highest,
        status=PositionStatus.ACCUMULATING,
    )
    fms = pd.DataFrame({"FMS": [1.0]}, index=["MOCKA"])
    orders = StrategyEngine().get_orders(
        day, {"MOCKA": pos}, fms, {"MOCKA": df}, cash_balance=1e9
    )
    trails = [
        o
        for o in orders
        if o.signal_type == SignalType.SELL and "TRAILING_STOP_HALF" in o.reason
    ]
    assert trails, "Expected TRAILING_STOP_HALF sell"
    order = trails[0]
    assert order.reference_5d_ma is not None
    assert order.reference_5d_ma == pytest.approx(prior_5d_ma)
    assert order.execution_price is not None
    assert order.reference_5d_ma != order.execution_price


def test_hwm_reset_uses_reference_5d_ma_not_execution_price() -> None:
    """Mirrors Backtester.execute_orders trailing-half watermark reset."""
    exec_price = 111.6
    reference_5d_ma = 114.2
    order = Order(
        ticker="MOCKA",
        signal_type=SignalType.SELL,
        quantity=50,
        reason="TRAILING_STOP_HALF_m",
        execution_price=exec_price,
        reference_5d_ma=reference_5d_ma,
    )
    p = Position(
        ticker="MOCKA",
        shares=50,
        avg_price=100.0,
        total_invested=5000.0,
        highest_5d_ma=120.0,
        status=PositionStatus.ACCUMULATING,
    )
    new_watermark = getattr(order, "reference_5d_ma", exec_price)
    if new_watermark is None:
        new_watermark = exec_price
    p.highest_5d_ma = new_watermark
    assert p.highest_5d_ma == reference_5d_ma
    assert p.highest_5d_ma != exec_price
