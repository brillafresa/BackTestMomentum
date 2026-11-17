"""
Harness: Hong Kong universe/FX + native as-of calendar (Momentum v4.5 / v5.0.2).

Purpose
-------
No network. Proves HK FX scale and native as-of clip (``harmonize_calendar``
default = no coverage drop; production FMS panel policy since v1.13.16).

How to run
----------
    python -m pytest tests/test_hk_and_native_asof.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.logic.analysis import FMSCalculator
from src.logic.fms_indicators import harmonize_calendar, returns_pct
from src.logic.universe import UniverseSimulator


def test_symbol_region_hk_maps_to_hkg() -> None:
    assert FMSCalculator._symbol_region("0700.HK") == "HKG"
    assert FMSCalculator._symbol_region("005930.KS") == "KOR"
    assert FMSCalculator._symbol_region("AAPL") == "USA"


def test_hk_price_scaled_by_hkdkrw_ffill_only() -> None:
    idx = pd.bdate_range("2024-01-02", periods=5)
    px = pd.Series([10.0] * 5, index=idx)
    # HKD missing day 0 — ffill only (no bfill)
    hkd = pd.Series([np.nan, 160.0, 160.0, 161.0, 161.0], index=idx)
    df = pd.DataFrame(
        {
            "Open": px,
            "High": px,
            "Low": px,
            "Close": px,
            "Adj Close": px,
            "Volume": 1e6,
        },
        index=idx,
    )
    out = FMSCalculator._krw_price_series_for_fms(
        "0700.HK", df, fx_usdkrw=None, fx_jpykrw=None, fx_hkdkrw=hkd
    )
    assert out.index.min() == idx[1]
    assert float(out.iloc[0]) == pytest.approx(10.0 * 160.0)


def test_universe_bypasses_finviz_numeric_filters_for_hk(tmp_path) -> None:
    """Like KR: .HK should not need $10 / 300k / SMA US screens."""
    from src.data.storage import StorageManager

    idx = pd.bdate_range("2023-01-02", periods=220)
    closes = np.full(220, 5.0)
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.full(220, 1_000),
        },
        index=idx,
    )
    ohlcv = tmp_path / "ohlcv"
    ohlcv.mkdir()
    df.to_parquet(ohlcv / "0700.HK.parquet")
    sim = UniverseSimulator(StorageManager(data_dir=str(ohlcv)))
    valid = sim.get_valid_universe(pd.Timestamp(idx[-1]), ["0700.HK"])
    assert "0700.HK" in valid


def test_universe_bypasses_finviz_for_jp_dot_t(tmp_path) -> None:
    from src.data.storage import StorageManager

    idx = pd.bdate_range("2023-01-02", periods=220)
    closes = np.full(220, 5.0)
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.full(220, 1_000),
        },
        index=idx,
    )
    ohlcv = tmp_path / "ohlcv"
    ohlcv.mkdir()
    df.to_parquet(ohlcv / "7203.T.parquet")
    sim = UniverseSimulator(StorageManager(data_dir=str(ohlcv)))
    valid = sim.get_valid_universe(pd.Timestamp(idx[-1]), ["7203.T"])
    assert "7203.T" in valid


def test_harmonize_clips_trailing_when_other_market_ahead() -> None:
    idx_short = pd.bdate_range("2025-01-02", periods=10)
    idx_long = pd.bdate_range("2025-01-02", periods=11)
    short = pd.Series(np.linspace(100.0, 110.0, 10), index=idx_short, name="US")
    long = pd.Series(np.linspace(1000.0, 1100.0, 11), index=idx_long, name="KR")
    # Production default: coverage=None (native as-of clip only)
    out = harmonize_calendar(pd.concat([short, long], axis=1))
    ahead = idx_long[-1]
    assert pd.isna(out.loc[ahead, "US"])
    assert pd.notna(out.loc[ahead, "KR"])
    assert out["US"].last_valid_index() == idx_short[-1]


def test_harmonize_three_markets_hk_ahead() -> None:
    idx_base = pd.bdate_range("2025-01-02", periods=10)
    idx_hk = pd.bdate_range("2025-01-02", periods=11)
    us = pd.Series(np.linspace(100.0, 110.0, 10), index=idx_base, name="US")
    kr = pd.Series(np.linspace(1000.0, 1100.0, 10), index=idx_base, name="KR")
    hk = pd.Series(np.linspace(50.0, 55.0, 11), index=idx_hk, name="HK")
    out = harmonize_calendar(pd.concat([us, kr, hk], axis=1))
    ahead = idx_hk[-1]
    assert pd.notna(out.loc[ahead, "HK"])
    assert pd.isna(out.loc[ahead, "US"])
    assert pd.isna(out.loc[ahead, "KR"])


def test_returns_pct_uses_native_last_valid() -> None:
    """Trailing NaN after native as-of must not shift lookback."""
    idx = pd.bdate_range("2025-01-02", periods=12)
    s = pd.Series(np.linspace(100.0, 111.0, 10), index=idx[:10])
    # Append two empty days as if another market printed
    panel = pd.DataFrame({"A": s.reindex(idx)})
    # Without native policy, last two are NaN; returns_pct should use last valid
    r = returns_pct(panel, 5)
    hist = s.ffill().dropna()
    expected = float(hist.iloc[-1] / hist.iloc[-6] - 1.0)
    assert float(r.loc["A"]) == pytest.approx(expected)


def test_fms_unchanged_when_other_market_trailing_day_appended() -> None:
    idx = pd.bdate_range("2024-01-02", periods=80)
    log_rets = np.full(79, 0.002)
    log_rets[-5:] = 0.04
    prices = 100.0 * np.exp(np.r_[0.0, np.cumsum(log_rets)])
    solo = pd.DataFrame({"JUMP": prices}, index=idx)

    solo_map = {
        "JUMP": pd.DataFrame(
            {
                "Open": prices,
                "High": prices * 1.01,
                "Low": prices * 0.99,
                "Close": prices,
                "Adj Close": prices,
                "Volume": np.full(80, 1_000_000),
            },
            index=idx,
        )
    }
    solo_fms = float(FMSCalculator.calculate_fms(solo_map).loc["JUMP", "FMS"])

    other_idx = idx.union([idx[-1] + pd.offsets.BDay(1)])
    other_px = np.r_[prices, prices[-1] * 1.01]
    mixed_map = {
        "JUMP": solo_map["JUMP"],
        "OTHER": pd.DataFrame(
            {
                "Open": other_px,
                "High": other_px * 1.01,
                "Low": other_px * 0.99,
                "Close": other_px,
                "Adj Close": other_px,
                "Volume": np.full(len(other_idx), 1_000_000),
            },
            index=other_idx,
        ),
    }
    mixed_fms = float(FMSCalculator.calculate_fms(mixed_map).loc["JUMP", "FMS"])
    assert mixed_fms == pytest.approx(solo_fms, rel=1e-9, abs=1e-9)
