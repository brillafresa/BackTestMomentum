"""
Harness: liquidity Group 2 force-liquidate by FMS bottom-half × Day-T mark KRW.

Purpose
-------
Prove that after midpoint Group 1, remaining liquidity/slot pressure force-liquidates
ACCUMULATING names in the FMS bottom half ordered by Day-T mark KRW
(``shares × Close × FX``), not by 1-month return and not limited to ``potential_buys``.

How to run
----------
From repo root (no network / no DataFetcher)::

    python -m pytest tests/test_force_liquidate_group2.py -q

Contract
--------
After Group 1 (midpoint), if still short cash or full slots:
- Pool = ACCUMULATING with FMS < ACCUM cohort median (not only potential_buys)
- Order by Day-T mark KRW ascending (shares × Close × FX); ticker tie-break
- Cap: ≤10 force-liquidations per day with Group 1
- Top-half FMS ACCUM are not Group 2 candidates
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
            "High": [c * 1.02 for c in closes],
            "Low": [c * 0.98 for c in closes],
            "Close": closes,
            "Adj Close": closes,
            "Volume": [1_000_000] * len(closes),
        },
        index=idx,
    )


def _uptrend(n: int = 80, last_close: float | None = None) -> pd.DataFrame:
    """Rising series so Day-T close stays above EMA midpoint (skip Group 1)."""
    closes = [100.0 + i * 0.5 for i in range(n)]
    if last_close is not None:
        closes[-1] = float(last_close)
    return _ohlcv(closes)


def test_group2_liquidates_smaller_mark_bottom_half_first():
    """
    Full slots; Group 1 does not fire (closes above midpoint).
    Bottom-half ACCUM: SMALL (tiny mark) and LARGE (huge mark).
    Group 2 must force-liquidate SMALL before LARGE.
    """
    engine = StrategyEngine(max_positions=4)
    n = 80
    day = _uptrend(n).index[-1]

    # Universe fillers (not held); Group2 uses ACCUM FMS median only
    scores = {f"U{i}": float(200 - i) for i in range(1, 11)}
    scores.update(
        {
            "TOPA": 40.0,
            "TOPB": 35.0,
            "LARGE": 12.0,
            "SMALL": 10.0,
            "ENTER": 50.0,  # wants a slot after force-liquidate
        }
    )
    fms = pd.DataFrame({"FMS": scores}).sort_values("FMS", ascending=False)

    # ACCUM cohort median of {40,35,12,10} = 23.5 → LARGE & SMALL are bottom half
    positions = {
        "TOPA": Position(
            "TOPA",
            shares=10,
            avg_price=100.0,
            total_invested=1000.0,
            highest_3d_median=100.0,
            status=PositionStatus.ACCUMULATING,
        ),
        "TOPB": Position(
            "TOPB",
            shares=10,
            avg_price=100.0,
            total_invested=1000.0,
            highest_3d_median=100.0,
            status=PositionStatus.ACCUMULATING,
        ),
        "LARGE": Position(
            "LARGE",
            shares=500,
            avg_price=100.0,
            total_invested=50_000.0,
            highest_3d_median=100.0,
            status=PositionStatus.ACCUMULATING,
        ),
        "SMALL": Position(
            "SMALL",
            shares=1,
            avg_price=100.0,
            total_invested=100.0,
            highest_3d_median=100.0,
            status=PositionStatus.ACCUMULATING,
        ),
    }

    data_map = {
        "TOPA": _uptrend(n),
        "TOPB": _uptrend(n),
        "LARGE": _uptrend(n),  # mark ≈ shares * last close
        "SMALL": _uptrend(n),
        "ENTER": _uptrend(n),
        **{f"U{i}": _uptrend(n) for i in range(1, 11)},
    }

    engine.get_orders(day, positions, fms, data_map, cash_balance=1e9)

    assert positions["SMALL"].status == PositionStatus.LIQUIDATING
    assert positions["LARGE"].status == PositionStatus.ACCUMULATING
    assert positions["TOPA"].status == PositionStatus.ACCUMULATING
    assert positions["TOPB"].status == PositionStatus.ACCUMULATING


def test_group2_skips_top_half_even_if_smaller_mark():
    """Top-half ACCUM with tiny mark must not be Group 2 prey when bottom-half exists."""
    engine = StrategyEngine(max_positions=3)
    n = 80
    day = _uptrend(n).index[-1]

    scores = {f"U{i}": float(200 - i) for i in range(1, 11)}
    scores.update({"STRONG": 40.0, "MID": 30.0, "WEAK": 5.0, "ENTER": 45.0})
    fms = pd.DataFrame({"FMS": scores}).sort_values("FMS", ascending=False)
    # median of {40,30,5}=30 → WEAK bottom; STRONG/MID top half

    positions = {
        "STRONG": Position(
            "STRONG",
            shares=1,  # tiny mark but top half
            avg_price=100.0,
            total_invested=100.0,
            highest_3d_median=100.0,
            status=PositionStatus.ACCUMULATING,
        ),
        "MID": Position(
            "MID",
            shares=10,
            avg_price=100.0,
            total_invested=1000.0,
            highest_3d_median=100.0,
            status=PositionStatus.ACCUMULATING,
        ),
        "WEAK": Position(
            "WEAK",
            shares=50,
            avg_price=100.0,
            total_invested=5000.0,
            highest_3d_median=100.0,
            status=PositionStatus.ACCUMULATING,
        ),
    }
    data_map = {
        "STRONG": _uptrend(n),
        "MID": _uptrend(n),
        "WEAK": _uptrend(n),
        "ENTER": _uptrend(n),
        **{f"U{i}": _uptrend(n) for i in range(1, 11)},
    }

    engine.get_orders(day, positions, fms, data_map, cash_balance=1e9)

    assert positions["WEAK"].status == PositionStatus.LIQUIDATING
    assert positions["STRONG"].status == PositionStatus.ACCUMULATING
