"""Unit tests for zero lookahead, t+1 Open forward targets, and delisting retention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.fms_lab.symbol_worker import (
    compute_voo_forward_table,
    extract_symbol_panel_rows,
)


def _make_ohlcv(
    dates: pd.DatetimeIndex,
    closes: np.ndarray,
    *,
    opens: np.ndarray | None = None,
    highs: np.ndarray | None = None,
    lows: np.ndarray | None = None,
    volume: float = 500_000.0,
) -> pd.DataFrame:
    c = np.asarray(closes, dtype=float)
    o = c * 0.998 if opens is None else np.asarray(opens, dtype=float)
    h = np.maximum(o, c) * 1.01 if highs is None else np.asarray(highs, dtype=float)
    lw = np.minimum(o, c) * 0.99 if lows is None else np.asarray(lows, dtype=float)
    return pd.DataFrame(
        {
            "Open": o,
            "High": h,
            "Low": lw,
            "Close": c,
            "Adj Close": c,
            "Volume": np.full(len(dates), volume, dtype=float),
        },
        index=dates,
    )


def test_zero_lookahead_future_mutation_leaves_features_and_tradeable_identical():
    dates = pd.bdate_range("2019-01-02", periods=320)
    rng = np.random.default_rng(123)
    steps = rng.normal(0.0015, 0.012, size=len(dates))
    closes = 50.0 * np.exp(np.cumsum(steps))
    df_orig = _make_ohlcv(dates, closes)

    fx_idx = pd.bdate_range("2018-06-01", periods=550)
    fx_orig = pd.Series(1200.0 + np.linspace(0.0, 80.0, len(fx_idx)), index=fx_idx)

    asof = dates[230]  # 231 bars <= asof (>= 200 US bars), 89 bars strictly > asof

    df_mut = df_orig.copy()
    future_mask = df_mut.index > asof
    # Wildly corrupt everything strictly after asof: crash 90%, huge volume, zero lows
    df_mut.loc[future_mask, "Open"] *= 0.25
    df_mut.loc[future_mask, "High"] *= 3.0
    df_mut.loc[future_mask, "Low"] *= 0.10
    df_mut.loc[future_mask, "Close"] *= 0.15
    df_mut.loc[future_mask, "Adj Close"] *= 0.15
    df_mut.loc[future_mask, "Volume"] = 1.0

    fx_mut = fx_orig.copy()
    fx_mut.loc[fx_mut.index > asof] = 2500.0

    r_orig = extract_symbol_panel_rows("TESTUS", df_orig, [asof], fx_usdkrw=fx_orig)
    r_mut = extract_symbol_panel_rows("TESTUS", df_mut, [asof], fx_usdkrw=fx_mut)

    assert len(r_orig) == 1 and len(r_mut) == 1
    target_prefixes = (
        "fwd_",
        "mae_",
        "mfe_",
        "hit_hs12_",
        "sustained_gain_",
        "entry_",
        "post_entry_",
    )
    feature_cols = [
        c for c in r_orig.columns if not c.startswith(target_prefixes)
    ]
    assert len(feature_cols) >= 35

    for col in feature_cols:
        v1 = r_orig[col].iloc[0]
        v2 = r_mut[col].iloc[0]
        if isinstance(v1, (float, np.floating)):
            if np.isnan(v1) and np.isnan(v2):
                continue
            assert abs(float(v1) - float(v2)) == 0.0, f"Lookahead leak in {col}: {v1} vs {v2}"
        else:
            assert v1 == v2, f"Lookahead leak in {col}: {v1} vs {v2}"

    # Meanwhile forward targets MUST reflect the future crash
    assert r_orig["fwd_ret_60d"].iloc[0] != r_mut["fwd_ret_60d"].iloc[0]


def test_t_plus_1_open_entry_exact_math_krw_alpha_mae_hs12_sustained():
    dates = pd.bdate_range("2020-01-02", periods=300)
    # Smooth steady uptrend up to index 210 so US UniverseSimulator passes
    closes = np.linspace(20.0, 40.0, len(dates))
    opens = closes.copy()
    highs = closes * 1.01
    lows = closes * 0.99

    t_idx = 210
    asof = dates[t_idx]
    # Entry at t_idx + 1 Open = 100.0
    opens[t_idx + 1] = 100.0
    highs[t_idx + 1] = 102.0
    lows[t_idx + 1] = 95.0
    closes[t_idx + 1] = 101.0

    # Set forward path after entry
    for k in range(2, 70):
        opens[t_idx + k] = 102.0
        highs[t_idx + k] = 105.0
        lows[t_idx + k] = 92.0  # -8% (does NOT hit -12% = 88.0)
        closes[t_idx + k] = 103.0

    closes[t_idx + 10] = 104.0
    closes[t_idx + 20] = 108.0
    closes[t_idx + 40] = 112.0
    closes[t_idx + 60] = 115.0  # +15% local
    highs[t_idx + 35] = 125.0  # +25% MFE within 60d

    df = _make_ohlcv(dates, closes, opens=opens, highs=highs, lows=lows)

    # FX: 1000 up to entry day, 1100 from t_idx + 20 onward (+10% FX tailwind)
    fx = pd.Series(1000.0, index=dates)
    fx.iloc[t_idx + 20 :] = 1100.0

    # VOO: flat 200 -> 202 (+1% local) from t+1 Open to t+60 Close
    voo_closes = np.full(len(dates), 200.0)
    voo_opens = np.full(len(dates), 200.0)
    voo_closes[t_idx + 60] = 202.0
    voo_df = _make_ohlcv(dates, voo_closes, opens=voo_opens)
    voo_fwd = compute_voo_forward_table(voo_df, [asof], fx)

    res = extract_symbol_panel_rows(
        "CLEANUP", df, [asof], fx_usdkrw=fx, voo_fwd=voo_fwd
    )
    assert len(res) == 1
    row = res.iloc[0]

    assert row["fwd_ret_local_10d"] == pytest.approx(0.04)
    assert row["fwd_ret_local_20d"] == pytest.approx(0.08)
    assert row["fwd_ret_local_40d"] == pytest.approx(0.12)
    assert row["fwd_ret_local_60d"] == pytest.approx(0.15)

    # KRW return at 60d: (115 * 1100) / (100 * 1000) - 1 = 1.265 - 1 = 0.265
    assert row["fwd_ret_60d"] == pytest.approx(0.265)
    # VOO KRW return at 60d: (202 * 1100) / (200 * 1000) - 1 = 0.111
    assert row["fwd_alpha_60d"] == pytest.approx(0.265 - 0.111)

    assert row["mae_low_20d"] == pytest.approx(92.0 / 100.0 - 1.0)
    assert row["mae_low_60d"] == pytest.approx(92.0 / 100.0 - 1.0)
    assert bool(row["hit_hs12_20d"]) is False
    assert bool(row["hit_hs12_60d"]) is False
    assert row["mfe_60d"] == pytest.approx(125.0 / 100.0 - 1.0)
    assert bool(row["sustained_gain_60d"]) is True

    # Now inject a single intraday dip to 88.0 (exact -12% boundary) at day t+30:
    lows_hs = lows.copy()
    lows_hs[t_idx + 30] = 88.0
    df_hs = _make_ohlcv(dates, closes, opens=opens, highs=highs, lows=lows_hs)
    row_hs = extract_symbol_panel_rows(
        "CLEANUP", df_hs, [asof], fx_usdkrw=fx, voo_fwd=voo_fwd
    ).iloc[0]
    assert bool(row_hs["hit_hs12_20d"]) is False
    assert bool(row_hs["hit_hs12_60d"]) is True
    assert bool(row_hs["sustained_gain_60d"]) is False


def test_post_entry_delisting_retains_realized_loss_without_survivorship_drop():
    # KR ticker needs >= 63 bars; suppose it trades 80 bars up to t, enters at t+1 Open=10000,
    # then crashes to 4000 on t+12 and delists forever (no t+20 / t+60 bars).
    dates = pd.bdate_range("2020-01-02", periods=93)
    closes = np.linspace(8000.0, 10000.0, len(dates))
    opens = closes.copy()
    lows = closes * 0.99
    highs = closes * 1.01

    t_idx = 80
    asof = dates[t_idx]
    opens[t_idx + 1] = 10000.0
    closes[t_idx + 1 :] = np.linspace(9500.0, 4000.0, len(dates) - (t_idx + 1))
    lows[t_idx + 1 :] = closes[t_idx + 1 :] * 0.98

    df = _make_ohlcv(dates, closes, opens=opens, highs=highs, lows=lows)
    res = extract_symbol_panel_rows("999990.KS", df, [asof])
    assert len(res) == 1
    row = res.iloc[0]
    assert bool(row["post_entry_delisted_60d"]) is True
    assert row["fwd_ret_60d"] == pytest.approx(4000.0 / 10000.0 - 1.0)
    assert bool(row["hit_hs12_60d"]) is True
    assert bool(row["sustained_gain_60d"]) is False
