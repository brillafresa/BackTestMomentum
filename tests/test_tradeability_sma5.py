"""
Harness: tradeability disqualification (Momentum v5.0.12 parity).

Purpose
-------
Lock ``FMSCalculator.calculate_tradeability_filters`` to Momentum
``core.tradeability`` rules (offline, no DataFetcher):

- Fatal volatility: any day in last 63 with True Range / prev_close > 30%
- Repeated downside: >= 4 days in last 20 with
  (low / SMA5(close)_t - 1) < -7%  (latest available Close SMA5; no shift)
- Open-print glitch: high==low==0 with valid prior bar → substitute prior H/L

How to run
----------
From repo root::

    python -m pytest tests/test_tradeability_sma5.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.logic.analysis import FMSCalculator


def _quiet_ohlc(n: int = 80, start: float = 100.0) -> pd.DataFrame:
    """Stable path: ~1% daily range, no extreme TR / downside."""
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    close = pd.Series(np.linspace(start, start * 1.05, n), index=idx)
    high = close * 1.005
    low = close * 0.995
    return pd.DataFrame(
        {
            "Open": close,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close,
            "Volume": [1_000_000] * n,
        },
        index=idx,
    )


def test_short_history_disqualifies() -> None:
    short = _quiet_ohlc(n=40)
    assert FMSCalculator.calculate_tradeability_filters(short) is True


def test_quiet_path_passes() -> None:
    assert FMSCalculator.calculate_tradeability_filters(_quiet_ohlc()) is False


def test_extreme_true_range_day_disqualifies() -> None:
    frame = _quiet_ohlc(n=80)
    frame.iloc[-5, frame.columns.get_loc("High")] = float(frame["Close"].iloc[-6]) * 1.35
    assert FMSCalculator.calculate_tradeability_filters(frame) is True


def test_repeated_sma5_downside_disqualifies() -> None:
    """Four lows >7% below same-bar SMA5(close) within 20d → DQ (Momentum v5.0.12)."""
    frame = _quiet_ohlc(n=80)
    ma5 = frame["Close"].rolling(5, min_periods=5).mean()
    for offset in (-2, -4, -6, -8):
        ref = float(ma5.iloc[offset])
        frame.iloc[offset, frame.columns.get_loc("Low")] = ref * 0.90
    assert FMSCalculator.calculate_tradeability_filters(frame) is True


def test_mild_sma5_dips_do_not_dq() -> None:
    """Four lows only 6% below SMA5 → pass."""
    frame = _quiet_ohlc(n=80)
    ma5 = frame["Close"].rolling(5, min_periods=5).mean()
    for offset in (-2, -4, -6, -8):
        ref = float(ma5.iloc[offset])
        frame.iloc[offset, frame.columns.get_loc("Low")] = ref * 0.94
    assert FMSCalculator.calculate_tradeability_filters(frame) is False


def test_prev_close_only_dips_do_not_dq_when_sma5_ok() -> None:
    """
    Rising path: lows deep vs prev_close (legacy DQ) but mild vs SMA5 → PASS.
    SMA5 lags the rise, so prev_close > SMA5 opens a gap between the two rules.
    """
    n = 80
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    # Steady rise so SMA5 < prev_close on recent bars.
    closes = np.linspace(100.0, 200.0, n)
    close = pd.Series(closes, index=idx)
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.002,
            "Low": close * 0.998,
            "Close": close,
            "Adj Close": close,
            "Volume": [1_000_000] * n,
        },
        index=idx,
    )
    ma5 = frame["Close"].rolling(5, min_periods=5).mean()
    for offset in (-2, -3, -4, -5):
        prev = float(frame["Close"].iloc[offset - 1])
        sma = float(ma5.iloc[offset])
        assert sma < prev, "need lagging SMA5 vs prev_close"
        low = 0.5 * (0.93 * prev + 0.93 * sma)  # between legacy trip and SMA5 floor
        assert low < 0.93 * prev
        assert low >= 0.93 * sma
        frame.iloc[offset, frame.columns.get_loc("Low")] = low
        if float(frame["High"].iloc[offset]) < low:
            frame.iloc[offset, frame.columns.get_loc("High")] = low * 1.01
    assert FMSCalculator.calculate_tradeability_filters(frame) is False


def test_zero_high_low_replaced_by_prior_does_not_false_dq() -> None:
    frame = _quiet_ohlc(n=80)
    frame.iloc[-1, frame.columns.get_loc("High")] = 0.0
    frame.iloc[-1, frame.columns.get_loc("Low")] = 0.0
    assert FMSCalculator.calculate_tradeability_filters(frame) is False


def test_disqualified_name_gets_fms_minus_999() -> None:
    frame = _quiet_ohlc(n=80)
    ma5 = frame["Close"].rolling(5, min_periods=5).mean()
    for offset in (-2, -4, -6, -8):
        frame.iloc[offset, frame.columns.get_loc("Low")] = float(ma5.iloc[offset]) * 0.90
    # Need enough history for FMS panel; reuse frame as sole ticker
    out = FMSCalculator.calculate_fms({"DQ": frame})
    assert not out.empty
    assert float(out.loc["DQ", "FMS"]) == -999.0
