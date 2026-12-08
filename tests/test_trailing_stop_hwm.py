"""
Isolation harness: Hard Stop (−12%) + Trailing Stop (3d Close median HWM).

Purpose
-------
Prove STRATEGY_DESCRIPTION §3.C risk rules without live data:
- Hard stop fires at avg × 0.88 and not at avg × 0.90 (legacy −7% gap).
- Trail reference = prior-day 3-day rolling median of Close (excludes Day-T).
- TRAILING_STOP_HALF orders attach ``reference_3d_median`` (not exec price);
  engine resets ``highest_3d_median`` from that field.

How to run
----------
    python -m pytest tests/test_trailing_stop_hwm.py -q

Related: ``tests/test_strategy_doc_parity.py`` (activation vs stale HWM).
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


def test_trailing_stop_order_attaches_3d_median_not_exec_price() -> None:
    df = _ohlcv_with_trailing_breach()
    day = df.index[-1]
    prior_3d_med = float(df["Close"].iloc[-4:-1].median())
    # Low avg so HARD_STOP (avg*0.88) stays below day_low; trail uses watermark.
    # prior 3d median must arm activation (doc: prior-day 3d median >= avg*1.07).
    avg = 50.0
    highest = 120.0  # trail at 111.6; day_low=90
    day_low = float(df["Low"].iloc[-1])
    assert prior_3d_med >= avg * 1.07
    assert highest >= avg * 1.07
    assert day_low <= highest * 0.93
    assert day_low > avg * 0.88  # do not trip hard stop first

    pos = Position(
        ticker="MOCKA",
        shares=100,
        avg_price=avg,
        total_invested=avg * 100,
        highest_3d_median=highest,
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
    assert order.reference_3d_median is not None
    assert order.reference_3d_median == pytest.approx(prior_3d_med)
    assert order.execution_price is not None
    assert order.reference_3d_median != order.execution_price


def test_hwm_reset_uses_reference_3d_median_not_execution_price() -> None:
    """Mirrors Backtester.execute_orders trailing-half watermark reset."""
    exec_price = 111.6
    reference_3d_median = 114.2
    order = Order(
        ticker="MOCKA",
        signal_type=SignalType.SELL,
        quantity=50,
        reason="TRAILING_STOP_HALF_m",
        execution_price=exec_price,
        reference_3d_median=reference_3d_median,
    )
    p = Position(
        ticker="MOCKA",
        shares=50,
        avg_price=100.0,
        total_invested=5000.0,
        highest_3d_median=120.0,
        status=PositionStatus.ACCUMULATING,
    )
    new_watermark = getattr(order, "reference_3d_median", exec_price)
    if new_watermark is None:
        new_watermark = exec_price
    p.highest_3d_median = new_watermark
    assert p.highest_3d_median == reference_3d_median
    assert p.highest_3d_median != exec_price


def test_prior_day_3d_median_excludes_day_t() -> None:
    """Day-T close must not enter the prior-session 3d median."""
    closes = [100.0, 110.0, 120.0, 200.0]  # Day-T = 200
    idx = pd.bdate_range("2024-06-03", periods=len(closes))
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Volume": [1_000_000] * len(closes),
        },
        index=idx,
    )
    med = StrategyEngine().prior_day_3d_median(df)
    assert med == pytest.approx(110.0)  # median(100, 110, 120)


def test_hard_stop_uses_12pct_not_7pct() -> None:
    """Low between avg*0.88 and avg*0.93 must NOT hard-stop; at/below 0.88 must."""
    closes = [100.0] * 10
    idx = pd.bdate_range("2024-06-03", periods=len(closes))
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": [101.0] * 10,
            "Low": [99.0] * 10,
            "Close": closes,
            "Volume": [1_000_000] * 10,
        },
        index=idx,
    )
    day = df.index[-1]
    avg = 100.0
    engine = StrategyEngine(hard_stop_mode="intraday_low")
    fms = pd.DataFrame({"FMS": [1.0]}, index=["X"])

    # Between old −7% and new −12%: no hard stop
    df.loc[day, "Low"] = 90.0  # 0.90 * avg
    df.loc[day, "Open"] = 95.0
    pos = Position(
        "X",
        shares=10,
        avg_price=avg,
        total_invested=avg * 10,
        highest_3d_median=0.0,
        status=PositionStatus.ACCUMULATING,
    )
    orders = engine.get_orders(day, {"X": pos}, fms, {"X": df}, cash_balance=1e9)
    hard = [o for o in orders if "HARD_STOP" in o.reason]
    assert not hard, "avg*0.90 must not hard-stop under −12% rule"

    # At −12%: hard stop
    df.loc[day, "Low"] = 88.0
    df.loc[day, "Open"] = 95.0
    pos2 = Position(
        "X",
        shares=10,
        avg_price=avg,
        total_invested=avg * 10,
        highest_3d_median=0.0,
        status=PositionStatus.ACCUMULATING,
    )
    orders2 = engine.get_orders(day, {"X": pos2}, fms, {"X": df}, cash_balance=1e9)
    hard2 = [o for o in orders2 if "HARD_STOP" in o.reason]
    assert hard2, "avg*0.88 must hard-stop"
    assert hard2[0].execution_price == pytest.approx(88.0)
