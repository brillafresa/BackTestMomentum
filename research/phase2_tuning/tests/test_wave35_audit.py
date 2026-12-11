"""Isolated unit tests for Phase 2 Wave 3.5 Anti-Overfitting Audit knobs."""

from __future__ import annotations

import pandas as pd
import pytest

from research.phase2_tuning.strategy_tuning import TuningConfig, TuningStrategyEngine
from src.logic.strategy import BuyLot, Position, PositionStatus, SignalType


def _make_ohlcv(dates: pd.DatetimeIndex, close: float = 50_000.0) -> pd.DataFrame:
    c = float(close)
    return pd.DataFrame(
        {"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1_000_000.0},
        index=dates,
    )


def _make_fms(rows: dict[str, tuple[float, bool]]) -> pd.DataFrame:
    data = [
        {"Ticker": t, "FMS": fms, "Tradeable": tr}
        for t, (fms, tr) in rows.items()
    ]
    return pd.DataFrame(data).set_index("Ticker")


def test_breadth_ma_long_custom_window():
    """breadth_ma_long=40 vs 80 evaluates cooling against the configured long window."""
    dates = pd.bdate_range("2025-01-02", periods=90)
    today = dates[-1]

    # Build 80-day history: first 40 days = 0.20, next 35 days = 0.05, last 5 days = 0.08
    # MA40 = mean(35*0.05 + 5*0.08) = 0.05375 -> MA5(0.08) >= MA40 -> NORMAL
    # MA80 = mean(40*0.20 + 35*0.05 + 5*0.08) = 0.126875 -> MA5(0.08) < MA80 -> BRAKE_HALF
    hist = [0.20] * 40 + [0.05] * 35 + [0.08] * 4
    rows = {f"L{i:02d}.KS": (8.0, True) for i in range(40)}
    for i in range(460):
        rows[f"W{i:03d}.KS"] = (2.0, True)
    fms = _make_fms(rows)  # 40/500 = 0.08

    eng40 = TuningStrategyEngine(
        TuningConfig(regime_brake_mode="breadth_trend", breadth_ma_short=5, breadth_ma_long=40)
    )
    eng40._breadth_history = list(hist[-40:])
    eng40._last_breadth_date = dates[-2]
    assert eng40._compute_regime_state(today, fms) == "NORMAL"

    eng80 = TuningStrategyEngine(
        TuningConfig(regime_brake_mode="breadth_trend", breadth_ma_short=5, breadth_ma_long=80)
    )
    eng80._breadth_history = list(hist)
    eng80._last_breadth_date = dates[-2]
    assert eng80._compute_regime_state(today, fms) == "BRAKE_HALF"


def test_index_gate_smas_custom_windows():
    """index_gate_smas=(40, 80) and (60, 120) evaluate 3-tier gate on custom windows."""
    dates = pd.bdate_range("2025-01-02", periods=130)
    today = dates[-1]

    # First 80 days = 120, next 49 days = 90, today = 95
    # tail(40) mean = 90.125 -> 95 >= SMA40 -> NORMAL
    # tail(60) mean = (10*120 + 49*90 + 95)/60 = 95.08 -> 95 < SMA60, tail(120) mean ~107.6 -> BRAKE_ZERO
    vals = [120.0] * 80 + [90.0] * 49 + [95.0]
    kr_idx = pd.Series(vals, index=dates)

    eng_fast = TuningStrategyEngine(
        TuningConfig(market_index_gate=True, index_gate_smas=(40, 80)),
        kr_idx=kr_idx,
    )
    eng_slow = TuningStrategyEngine(
        TuningConfig(market_index_gate=True, index_gate_smas=(60, 120)),
        kr_idx=kr_idx,
    )
    assert eng_fast._compute_market_states(today)["KOR"] == "NORMAL"
    assert eng_slow._compute_market_states(today)["KOR"] == "BRAKE_ZERO"


def test_a3_loo_no_pos_cap_keeps_dynamic_budget():
    """A3_LOO_NoPosCap disables position cost cap while retaining equity-proportional dynamic budgets."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    today = dates[-1]

    # Huge existing cost (50M KRW) would be blocked by 4% cap on 600M equity (24M),
    # but A3_LOO_NoPosCap has max_position_cost_krw=None & dynamic_cap_equity_pct=None -> buys at 0.35% * 600M = 2.1M!
    pos = Position(
        ticker="005930.KS",
        shares=1000,
        avg_price=50_000.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(date=dates[-10], shares=1000, price=50_000.0)],
    )
    eng = TuningStrategyEngine(
        TuningConfig(
            max_position_cost_krw=None,
            dynamic_cap_equity_pct=None,
            dynamic_budget_equity_pct=(0.0035, 0.0023),
        )
    )
    orders = eng.get_orders(
        today,
        {"005930.KS": pos},
        _make_fms({"005930.KS": (8.5, True)}),
        {"005930.KS": _make_ohlcv(dates, 50_000.0)},
        cash_balance=550_000_000.0,  # + 50M pos = 600M total equity
    )
    buys = [o for o in orders if o.signal_type == SignalType.BUY]
    assert len(buys) == 1
    assert buys[0].target_value == pytest.approx(2_100_000.0)
