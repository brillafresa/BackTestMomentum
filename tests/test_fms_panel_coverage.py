"""
Harness: FMS multi-market panel must not drop short-listed names by coverage.

Purpose
-------
Lock production policy after the single-name drought diagnosis:

1. ``harmonize_calendar(..., coverage=None)`` keeps columns that only cover a
   suffix of a long shared calendar (listing / FX start), while still clipping
   trailing NaNs past each column's last valid print.
2. Monte Carlo / backtest windows must not start before ``MIN_BACKTEST_START``
   (FX history floor + ~200 bday warm-up).

How to run
----------
    python -m pytest tests/test_fms_panel_coverage.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.logic.analysis import FMSCalculator
from src.logic.fms_indicators import harmonize_calendar
from src.logic.sim_bounds import FX_HISTORY_FLOOR, MIN_BACKTEST_START


def test_harmonize_keeps_short_column_on_long_shared_calendar() -> None:
    """Long KR history + short US (FX-like) suffix must both survive."""
    idx_long = pd.bdate_range("2009-04-17", periods=800)
    idx_short = pd.bdate_range("2016-11-17", periods=200)
    kr = pd.Series(np.linspace(100.0, 200.0, len(idx_long)), index=idx_long, name="KR")
    us = pd.Series(np.linspace(50.0, 80.0, len(idx_short)), index=idx_short, name="US")
    panel = pd.concat([kr, us], axis=1)
    # Old production coverage=0.5 would drop US on this shape.
    dropped = harmonize_calendar(panel, coverage=0.5)
    assert "US" not in dropped.columns

    kept = harmonize_calendar(panel, coverage=None)
    assert "KR" in kept.columns and "US" in kept.columns
    assert kept["US"].last_valid_index() == idx_short[-1]
    # Day before US starts remains NaN for US (no fabricated pre-listing path)
    before = idx_short[0] - pd.offsets.BDay(1)
    if before in kept.index:
        assert pd.isna(kept.loc[before, "US"])


def test_harmonize_still_clips_trailing_past_native_asof() -> None:
    idx_short = pd.bdate_range("2025-01-02", periods=10)
    idx_long = pd.bdate_range("2025-01-02", periods=11)
    short = pd.Series(np.linspace(100.0, 110.0, 10), index=idx_short, name="US")
    long = pd.Series(np.linspace(1000.0, 1100.0, 11), index=idx_long, name="KR")
    out = harmonize_calendar(pd.concat([short, long], axis=1), coverage=None)
    ahead = idx_long[-1]
    assert pd.isna(out.loc[ahead, "US"])
    assert pd.notna(out.loc[ahead, "KR"])


def test_calculate_fms_retains_short_us_when_kr_extends_panel() -> None:
    """Integration: production calculate_fms path must not wipe the US name."""
    idx_kr = pd.bdate_range("2009-04-17", periods=600)
    idx_us = pd.bdate_range("2016-11-17", periods=300)
    # Enough history for tradeability (≥63) and features
    kr = pd.DataFrame(
        {
            "Open": np.linspace(100, 150, len(idx_kr)),
            "High": np.linspace(101, 151, len(idx_kr)),
            "Low": np.linspace(99, 149, len(idx_kr)),
            "Close": np.linspace(100, 150, len(idx_kr)),
            "Adj Close": np.linspace(100, 150, len(idx_kr)),
            "Volume": [1_000_000] * len(idx_kr),
        },
        index=idx_kr,
    )
    us = pd.DataFrame(
        {
            "Open": np.linspace(50, 70, len(idx_us)),
            "High": np.linspace(51, 71, len(idx_us)),
            "Low": np.linspace(49, 69, len(idx_us)),
            "Close": np.linspace(50, 70, len(idx_us)),
            "Adj Close": np.linspace(50, 70, len(idx_us)),
            "Volume": [2_000_000] * len(idx_us),
        },
        index=idx_us,
    )
    # Flat FX so KRW scale does not invent holes inside US span
    fx = pd.Series(1100.0, index=pd.bdate_range("2016-01-01", periods=800))
    out = FMSCalculator.calculate_fms(
        {"102110.KS": kr, "HPQ": us},
        fx_usdkrw=fx,
        fx_jpykrw=fx,
        fx_hkdkrw=fx,
    )
    assert not out.empty
    assert "HPQ" in out.index
    assert "102110.KS" in out.index


def test_min_backtest_start_after_fx_floor_and_warmup() -> None:
    assert MIN_BACKTEST_START >= FX_HISTORY_FLOOR
    # ~200 business days after FX floor (universe SMA200 warm-up)
    warmup = pd.bdate_range(FX_HISTORY_FLOOR, periods=201)[-1]
    assert MIN_BACKTEST_START == warmup


def test_monte_carlo_valid_starts_respect_floor() -> None:
    from src.engine.monte_carlo import MonteCarloRunner

    starts = MonteCarloRunner.valid_start_dates(days_per_sim=252)
    assert len(starts) > 0
    assert starts.min() >= MIN_BACKTEST_START


def test_backtester_clamps_start_before_floor() -> None:
    """Early caller start must clamp; loop uses clamped start_date."""
    from src.engine.backtester import Backtester

    early = pd.Timestamp("2010-01-04")
    bt = Backtester(
        early,
        pd.Timestamp("2010-02-01"),
        storage=None,
        write_snapshots=False,
        fx_usdkrw=pd.Series(dtype=float),
        fx_jpykrw=pd.Series(dtype=float),
        fx_hkdkrw=pd.Series(dtype=float),
        strategy_preset="legacy_v125",
    )
    assert bt.start_date == MIN_BACKTEST_START
    assert bt.end_date >= bt.start_date
