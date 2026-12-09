"""Unit tests for Final Gate quantitative metrics & cost sensitivity math.

Purpose:
    Verify MDD peak/trough/recovery, FIFO round-trip win-rate & Profit Factor,
    one-way transaction-cost compounding drag, VOO+Cash blend, implied Invested
    return, and benchmark-relative Alpha/Beta/Active CAGR calculations.

Run:
    python -m pytest research/final_gate/tests/test_report_final_gate.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.final_gate.report_final_gate import (
    _apply_cost_drag,
    _curve_metrics,
    _fifo_roundtrip_stats,
    _invested_only_curve,
    _relative_stats,
    _voo_cash_blend_curve,
)


def test_curve_metrics_and_mdd_recovery():
    dates = pd.bdate_range("2020-01-01", periods=5)
    eq = pd.Series([100.0, 120.0, 90.0, 110.0, 125.0], index=dates)
    m = _curve_metrics(eq, initial_capital=100.0)
    assert m["total_return_pct"] == pytest.approx(25.0)
    assert m["mdd_pct"] == pytest.approx(-25.0)
    assert m["mdd_peak_date"] == str(dates[1].date())
    assert m["mdd_trough_date"] == str(dates[2].date())
    assert m["mdd_recovery_date"] == str(dates[4].date())


def test_fifo_roundtrip_win_rate_and_profit_factor():
    fills = pd.DataFrame(
        [
            {"date": pd.Timestamp("2025-01-02"), "ticker": "A.KS", "side": "BUY", "quantity": 10, "amount_krw": 1_000_000.0, "position_closed": False},
            {"date": pd.Timestamp("2025-01-03"), "ticker": "A.KS", "side": "SELL", "quantity": 10, "amount_krw": 1_300_000.0, "position_closed": True},
            {"date": pd.Timestamp("2025-01-02"), "ticker": "B.KS", "side": "BUY", "quantity": 10, "amount_krw": 1_000_000.0, "position_closed": False},
            {"date": pd.Timestamp("2025-01-04"), "ticker": "B.KS", "side": "SELL", "quantity": 10, "amount_krw": 900_000.0, "position_closed": True},
        ]
    )
    st = _fifo_roundtrip_stats(fills, None, None, None, None)
    assert st["roundtrip_count"] == 2
    assert st["roundtrip_win_rate_pct"] == pytest.approx(50.0)
    assert st["roundtrip_profit_factor"] == pytest.approx(3.0)  # +300k / |-100k|
    assert st["roundtrip_net_realized_krw"] == pytest.approx(200_000.0)


def test_cost_drag_deducts_exact_oneway_bps():
    dates = pd.bdate_range("2025-01-02", periods=3)
    eq = pd.Series([100_000_000.0, 100_000_000.0, 100_000_000.0], index=dates)
    fills = pd.DataFrame(
        [{"date": dates[1], "amount_krw": 100_000_000.0}]
    )
    net_eq, gross_cost = _apply_cost_drag(eq, 100_000_000.0, fills, oneway_rate=0.002)
    assert gross_cost == pytest.approx(200_000.0)
    assert net_eq.iloc[-1] == pytest.approx(99_800_000.0)


def test_voo_cash_blend_and_invested_curve():
    dates = pd.bdate_range("2025-01-02", periods=4)
    voo = pd.Series([100.0, 110.0, 110.0, 121.0], index=dates)
    # 50% cash -> half daily VOO return (+5%, 0%, +5%) -> 1.05 * 1.05 = 1.1025
    blend = _voo_cash_blend_curve(voo, avg_cash_weight=0.5, initial_capital=100.0)
    assert blend.iloc[-1] == pytest.approx(110.25)

    # Portfolio with 50% cash earning +5% on Day 1 -> implied invested return is +10%
    eq_df = pd.DataFrame(
        {
            "date": dates,
            "equity": [100.0, 105.0, 105.0, 110.25],
            "cash": [50.0, 52.5, 52.5, 55.125],
        }
    )
    inv = _invested_only_curve(eq_df, initial_capital=100.0)
    assert inv["invested_total_return_pct"] == pytest.approx(21.0)


def test_relative_stats_identical_series():
    dates = pd.bdate_range("2024-01-02", periods=60)
    eq = pd.Series(100.0 * (1.001 ** np.arange(60)), index=dates)
    rel = _relative_stats(eq, eq, 100.0, 100.0)
    assert rel["active_cagr_pct"] == pytest.approx(0.0, abs=1e-9)
    assert rel["beta"] == pytest.approx(1.0, abs=1e-6)
    assert rel["alpha_ann_pct"] == pytest.approx(0.0, abs=1e-6)
