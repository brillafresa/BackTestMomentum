"""
Harness: Priority-2 trend exit cut 0.75 (Momentum v5.2.0, FMS_ACTION_CUT_EXIT).

- Exit (ACCUMULATING -> LIQUIDATING) only when finite FMS < 0.75 (exclusive).
- Rescue (LIQUIDATING -> ACCUMULATING, trend_exit only) when FMS >= 0.75.
- Budget cuts 7.5 / 4.5 unchanged. Hold band is 0.75 <= FMS < 4.5.
- Old exit cut 1.5 and the 0.9 / 1.0 "exit" examples no longer trigger a trend exit.

How to run
----------
From repo root::

    python -m pytest tests/test_trend_exit_cut_075.py -q
"""

from __future__ import annotations

from typing import List

import pandas as pd
import pytest

from src.logic.strategy import LIQ_REASON_TREND_EXIT, Position, PositionStatus, StrategyEngine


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


def _accum(ticker: str = "T", avg_price: float = 50.0) -> Position:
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


def test_exit_cut_constant_is_075():
    assert StrategyEngine.FMS_CUT_EXIT == 0.75


def test_budget_cuts_unchanged():
    assert StrategyEngine.FMS_CUT_ACCUM_HIGH == 7.5
    assert StrategyEngine.FMS_CUT_ACCUM_MID == 4.5


@pytest.mark.parametrize("fms", [0.75, 0.9, 1.0, 1.5, 4.4])
def test_hold_band_from_075_stays_accumulating(fms):
    pos = _run(fms)
    assert pos.status == PositionStatus.ACCUMULATING


@pytest.mark.parametrize("fms", [0.7499, 0.5, 0.0])
def test_fms_below_075_triggers_trend_exit(fms):
    pos = _run(fms)
    assert pos.status == PositionStatus.LIQUIDATING
    assert pos.newly_liquidating is True
    assert pos.liquidation_reason == LIQ_REASON_TREND_EXIT


def test_helper_boundaries_exclusive_exit_inclusive_rescue():
    engine = StrategyEngine()
    just_below = pd.DataFrame({"FMS": [0.7499]}, index=["T"])
    at_cut = pd.DataFrame({"FMS": [0.75]}, index=["T"])
    assert engine.meets_trend_exit_gate("T", just_below) is True
    assert engine.meets_trend_exit_gate("T", at_cut) is False
    assert engine.meets_rescue_gate("T", at_cut) is True
    assert engine.meets_rescue_gate("T", just_below) is False


def test_old_cut_15_is_no_longer_exit():
    engine = StrategyEngine()
    fms_1_0 = pd.DataFrame({"FMS": [1.0]}, index=["T"])
    assert engine.meets_trend_exit_gate("T", fms_1_0) is False
