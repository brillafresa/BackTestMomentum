"""
Harness: Momentum parity for universe filters and FMS panel wiring.

Catches inequality / leverage / calendar mistakes (lesson from Perf Half `>` vs `>=`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.storage import StorageManager
from src.logic.analysis import FMSCalculator
from src.logic.fms_indicators import harmonize_calendar
from src.logic.universe import UniverseSimulator


def test_four_letter_x_ticker_not_auto_leverage_without_name() -> None:
    """Momentum: *X 4-letter only if name has LEVERAGE/INVERSE/ULTRA."""
    sim = UniverseSimulator()
    assert sim.is_leveraged_or_inverse("TQQQ") is True
    assert sim.is_leveraged_or_inverse("FLEX") is False  # must not false-positive
    assert sim.is_leveraged_or_inverse("IMAX") is False
    assert (
        sim.is_leveraged_or_inverse("ABCD", name="Something Ultra Bull Fund") is True
        or sim.is_leveraged_or_inverse("GOOX") is True
    )


def test_sma_equality_passes_like_momentum_local(tmp_path) -> None:
    """Momentum local: Price/SMA >= 1.0 → equality passes."""
    idx = pd.bdate_range("2023-01-02", periods=220)
    # Rising then flat so last close == SMA50 and SMA200 windows can be equalized carefully
    closes = np.full(220, 50.0)
    closes[:200] = np.linspace(20.0, 50.0, 200)
    # Perfect flat last 200 → SMA200 == 50 == close; need half/quarter > 0 though
    # So: rise until -127, then slight rise so perf_h > 0, but on last day set close == sma
    closes = np.linspace(20.0, 40.0, 220)
    # Force last close equal to trailing SMA50 by construction after computing...
    # Simpler: use constant 50 for last 200 days after early rise for perf, then adjust last.
    early = np.linspace(20.0, 50.0, 94)
    mid = np.linspace(50.0, 55.0, 126)  # half window up
    closes = np.concatenate([early, mid])
    assert len(closes) == 220
    # Overwrite last 50 closes to constant = last so SMA50 == close
    last = float(closes[-1])
    closes[-50:] = last
    # After that SMA200 may be < last if earlier lower — good, close > sma200
    # Ensure SMA50 == last
    assert abs(closes[-50:].mean() - last) < 1e-9

    df = pd.DataFrame(
        {
            "Open": closes,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.full(220, 500_000),
        },
        index=idx,
    )
    ohlcv = tmp_path / "ohlcv"
    ohlcv.mkdir()
    df.to_parquet(ohlcv / "EQSMA.parquet")
    sim = UniverseSimulator(StorageManager(data_dir=str(ohlcv)))
    valid = sim.get_valid_universe(pd.Timestamp(idx[-1]), ["EQSMA"])
    assert "EQSMA" in valid, "close == SMA50 must pass (Momentum >= 1.0)"


def test_fx_align_ffill_only_no_bfill() -> None:
    idx = pd.bdate_range("2024-01-02", periods=5)
    prices = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0], index=idx)
    # FX missing first two days — ffill alone cannot invent them; bfill would
    fx = pd.Series([np.nan, np.nan, 1300.0, 1300.0, 1300.0], index=idx)
    df = pd.DataFrame(
        {
            "Open": prices,
            "High": prices,
            "Low": prices,
            "Close": prices,
            "Adj Close": prices,
            "Volume": 1e6,
        },
        index=idx,
    )
    out = FMSCalculator._krw_price_series_for_fms("TEST", df, fx, None)
    # First two should be dropped (no bfill), not fabricated with 1300
    assert out.index.min() == idx[2]


def test_calculate_fms_uses_harmonize_not_intersection_trap() -> None:
    """Short ticker must not wipe shared panel via dropna(how='any')."""
    idx_long = pd.bdate_range("2023-01-02", periods=100)
    idx_short = idx_long[-70:]  # still >= 63
    long_px = 100.0 * np.exp(np.cumsum(np.full(100, 0.004)))
    short_px = 100.0 * np.exp(np.cumsum(np.full(70, 0.004)))

    def ohlcv(closes, index):
        return pd.DataFrame(
            {
                "Open": closes,
                "High": closes * 1.01,
                "Low": closes * 0.99,
                "Close": closes,
                "Adj Close": closes,
                "Volume": np.full(len(closes), 1_000_000),
            },
            index=index,
        )

    data_map = {
        "LONG": ohlcv(long_px, idx_long),
        "SHORT": ohlcv(short_px, idx_short),
    }
    # No FX needed (treated as USA without fx → raw prices)
    fms_df = FMSCalculator.calculate_fms(data_map)
    assert not fms_df.empty
    assert "LONG" in fms_df.index
    assert "SHORT" in fms_df.index


def test_harmonize_calendar_available_for_panel() -> None:
    idx = pd.bdate_range("2024-01-02", periods=10)
    a = pd.Series(np.arange(10.0) + 1, index=idx)
    b = pd.Series(np.arange(7.0) + 1, index=idx[:7])
    panel = pd.DataFrame({"A": a, "B": b})
    out = harmonize_calendar(panel)  # production: no coverage drop
    assert "A" in out.columns
    # B should not invent bars past last valid
    assert out["B"].last_valid_index() == idx[6]
