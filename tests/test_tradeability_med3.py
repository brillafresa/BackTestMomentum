"""
Harness: tradeability (Momentum v5.0.15 MED3 rules + v5.1.0 Tradeable schema).

Purpose
-------
Lock ``FMSCalculator.calculate_tradeability_filters`` /
``evaluate_tradeability`` to Momentum ``core.tradeability`` rules
(offline, no DataFetcher):

- Fatal volatility: any day in last 63 with True Range / prev_close > 30%
- Repeated downside: >= 4 days in last 20 with
  (low / MED3(close)_t - 1) < -7%  (3-day close median; no shift)
- Open-print glitch: high==low==0 with valid prior bar → substitute prior H/L
- Snapshot schema (v5.1.0): pure ``FMS`` + ``Tradeable`` + ``Filter_Status``
  (no FMS=-999 overwrite)

How to run
----------
From repo root::

    python -m pytest tests/test_tradeability_med3.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.logic.analysis import FMSCalculator
from src.logic.fms_fingerprint import TRADEABILITY_VERSION
from src.logic.fms_indicators import rolling_close_median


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


def test_tradeability_version_is_med3() -> None:
    assert "med3" in TRADEABILITY_VERSION
    assert "tradeable" in TRADEABILITY_VERSION


def test_rolling_close_median_matches_pandas() -> None:
    s = pd.Series([1.0, 3.0, 2.0, 9.0, 4.0])
    got = rolling_close_median(s, window=3)
    expect = s.rolling(3, min_periods=3).median()
    pd.testing.assert_series_equal(got, expect)


def test_short_history_disqualifies() -> None:
    short = _quiet_ohlc(n=40)
    assert FMSCalculator.calculate_tradeability_filters(short) is True


def test_quiet_path_passes() -> None:
    assert FMSCalculator.calculate_tradeability_filters(_quiet_ohlc()) is False


def test_extreme_true_range_day_disqualifies() -> None:
    frame = _quiet_ohlc(n=80)
    frame.iloc[-5, frame.columns.get_loc("High")] = float(frame["Close"].iloc[-6]) * 1.35
    assert FMSCalculator.calculate_tradeability_filters(frame) is True


def test_repeated_med3_downside_disqualifies() -> None:
    """Four lows >7% below same-bar MED3(close) within 20d → DQ (Momentum v5.0.15)."""
    frame = _quiet_ohlc(n=80)
    med3 = rolling_close_median(frame["Close"], window=3)
    for offset in (-2, -4, -6, -8):
        ref = float(med3.iloc[offset])
        frame.iloc[offset, frame.columns.get_loc("Low")] = ref * 0.90
    assert FMSCalculator.calculate_tradeability_filters(frame) is True


def test_mild_med3_dips_do_not_dq() -> None:
    """Four lows only 6% below MED3 → pass."""
    frame = _quiet_ohlc(n=80)
    med3 = rolling_close_median(frame["Close"], window=3)
    for offset in (-2, -4, -6, -8):
        ref = float(med3.iloc[offset])
        frame.iloc[offset, frame.columns.get_loc("Low")] = ref * 0.94
    assert FMSCalculator.calculate_tradeability_filters(frame) is False


def test_sma5_deep_but_med3_mild_does_not_dq() -> None:
    """
    On a decline SMA5 lags above MED3. Lows deep vs SMA5 but mild vs MED3
    must PASS under v5.0.15 (would have DQ'd under v5.0.12 SMA5 rule).
    """
    n = 80
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    closes = np.linspace(200.0, 100.0, n)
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
    sma5 = frame["Close"].rolling(5, min_periods=5).mean()
    med3 = rolling_close_median(frame["Close"], window=3)
    hit = 0
    for offset in range(-2, -16, -1):
        sma = float(sma5.iloc[offset])
        med = float(med3.iloc[offset])
        if not (np.isfinite(sma) and np.isfinite(med)):
            continue
        if sma <= med:
            continue
        # Between floors: deep vs SMA5, mild vs MED3
        low = 0.5 * (0.93 * sma + 0.93 * med)
        assert low < 0.93 * sma
        assert low >= 0.93 * med
        frame.iloc[offset, frame.columns.get_loc("Low")] = low
        if float(frame["High"].iloc[offset]) < low:
            frame.iloc[offset, frame.columns.get_loc("High")] = low * 1.01
        hit += 1
        if hit >= 4:
            break
    assert hit >= 4, "need four SMA5-vs-MED3 gap bars"
    assert FMSCalculator.calculate_tradeability_filters(frame) is False


def test_prev_close_only_dips_do_not_dq_when_med3_ok() -> None:
    """
    Spike-prev bars: lows deep vs prev_close (legacy) but mild vs MED3 → PASS.
    MED3 equals the middle of the 3-day window, so a one-day spike in prev_close
    opens a gap vs median (monotonic paths have MED3 == prev_close).
    """
    frame = _quiet_ohlc(n=80)
    # Spikes at t-1 for target offsets so med3(t) < prev_close(t).
    for offset in (-2, -4, -6, -8):
        base = float(frame["Close"].iloc[offset])
        frame.iloc[offset - 1, frame.columns.get_loc("Close")] = base * 1.25
        frame.iloc[offset - 1, frame.columns.get_loc("Adj Close")] = base * 1.25
        frame.iloc[offset - 1, frame.columns.get_loc("Open")] = base * 1.25
        frame.iloc[offset - 1, frame.columns.get_loc("High")] = base * 1.26
        frame.iloc[offset - 1, frame.columns.get_loc("Low")] = base * 1.24
    med3 = rolling_close_median(frame["Close"], window=3)
    for offset in (-2, -4, -6, -8):
        prev = float(frame["Close"].iloc[offset - 1])
        med = float(med3.iloc[offset])
        assert med < prev, "need MED3 below spiked prev_close"
        low = 0.5 * (0.93 * prev + 0.93 * med)
        assert low < 0.93 * prev
        assert low >= 0.93 * med
        frame.iloc[offset, frame.columns.get_loc("Low")] = low
        if float(frame["High"].iloc[offset]) < low:
            frame.iloc[offset, frame.columns.get_loc("High")] = low * 1.01
    assert FMSCalculator.calculate_tradeability_filters(frame) is False


def test_zero_high_low_replaced_by_prior_does_not_false_dq() -> None:
    frame = _quiet_ohlc(n=80)
    frame.iloc[-1, frame.columns.get_loc("High")] = 0.0
    frame.iloc[-1, frame.columns.get_loc("Low")] = 0.0
    assert FMSCalculator.calculate_tradeability_filters(frame) is False


def test_disqualified_name_gets_tradeable_false_pure_fms() -> None:
    frame = _quiet_ohlc(n=80)
    med3 = rolling_close_median(frame["Close"], window=3)
    for offset in (-2, -4, -6, -8):
        frame.iloc[offset, frame.columns.get_loc("Low")] = float(med3.iloc[offset]) * 0.90
    out = FMSCalculator.calculate_fms({"DQ": frame})
    assert not out.empty
    assert "Tradeable" in out.columns
    assert "Filter_Status" in out.columns
    assert bool(out.loc["DQ", "Tradeable"]) is False
    fms_val = float(out.loc["DQ", "FMS"])
    assert np.isfinite(fms_val)
    assert fms_val != pytest.approx(-999.0)
    assert "MED3" in str(out.loc["DQ", "Filter_Status"])


def test_coerce_tradeable_nan_fail_closed() -> None:
    from src.logic.tradeable import coerce_tradeable

    assert coerce_tradeable(True) is True
    assert coerce_tradeable(False) is False
    assert coerce_tradeable(float("nan")) is False
    assert coerce_tradeable(None) is False
    assert coerce_tradeable("yes") is True
