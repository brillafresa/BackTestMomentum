"""Isolated unit tests for Phase 2 Wave 2 TuningStrategyEngine knobs."""

from __future__ import annotations

import pandas as pd
import pytest

from research.phase2_tuning.strategy_tuning import TuningConfig, TuningStrategyEngine
from src.logic.strategy import (
    ActionStatus,
    BuyLot,
    Position,
    PositionStatus,
    SignalType,
)


def _make_ohlcv(
    dates: pd.DatetimeIndex,
    close: float = 100.0,
    low: float | None = None,
    high: float | None = None,
    open_px: float | None = None,
) -> pd.DataFrame:
    c = float(close)
    o = c if open_px is None else float(open_px)
    lo = c if low is None else float(low)
    hi = c if high is None else float(high)
    return pd.DataFrame(
        {"Open": o, "High": hi, "Low": lo, "Close": c, "Volume": 1_000_000.0},
        index=dates,
    )


def _make_fms(rows: dict[str, tuple[float, bool]]) -> pd.DataFrame:
    data = [
        {"Ticker": t, "FMS": fms, "Tradeable": tr}
        for t, (fms, tr) in rows.items()
    ]
    return pd.DataFrame(data).set_index("Ticker")


def test_krw_denominated_hard_stop_and_trailing_backsolve():
    """Local -3% + USD/KRW -12% (-14.6% KRW) fires KRW hard stop; KRW trailing back-solves local price."""
    dates = pd.bdate_range("2026-01-02", periods=20)
    d_entry = dates[5]
    d_hs = dates[15]

    # USD/KRW: 1500 at entry, drops -12% to 1320 on d_hs
    fx_usd = pd.Series(1500.0, index=dates)
    fx_usd.loc[d_hs] = 1320.0

    # Local price: 100 at entry, only -3% (97.0) on d_hs -> local does NOT breach -12%, KRW = 97*1320 = 128,040 <= 150,000*0.88 = 132,000
    df_us = _make_ohlcv(dates, close=100.0)
    df_us.loc[d_hs, ["Open", "High", "Low", "Close"]] = 97.0

    fms = _make_fms({"AAPL": (8.0, True)})
    pos = Position(
        ticker="AAPL",
        shares=10,
        avg_price=100.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(date=d_entry, shares=10, price=100.0)],
    )

    eng = TuningStrategyEngine(TuningConfig(krw_denominated_stops=True))
    orders = eng.get_orders(
        d_hs,
        {"AAPL": pos},
        fms,
        {"AAPL": df_us.loc[:d_hs]},
        cash_balance=50_000_000.0,
        fx_usdkrw=fx_usd,
    )
    hs_orders = [o for o in orders if o.signal_type == SignalType.SELL and "HARD_STOP" in o.reason]
    assert len(hs_orders) == 1
    assert hs_orders[0].ticker == "AAPL"
    assert hs_orders[0].execution_price is None  # daily_close_next_open

    # Trailing stop KRW back-solve test:
    # Entry at 100 * 1400 = 140,000 KRW; prior 3d median in KRW = 120 * 1400 = 168,000 (>= 140k*1.07)
    # Set HWM_KRW = 168,000 -> trail_stop_krw = 168,000 * 0.93 = 156,240
    # Today fx = 1300 -> trail_stop_local = 156,240 / 1300 = 120.1846...
    # Day open = 121.0, Day low = 119.0 (119*1300=154,700 <= 156,240) -> exec_price = trail_stop_local
    d_ts = dates[16]
    fx_ts = pd.Series(1400.0, index=dates)
    fx_ts.loc[d_ts] = 1300.0

    df_ts = _make_ohlcv(dates, close=120.0)
    df_ts.loc[d_ts, "Open"] = 121.0
    df_ts.loc[d_ts, "High"] = 122.0
    df_ts.loc[d_ts, "Low"] = 119.0
    df_ts.loc[d_ts, "Close"] = 120.0

    pos_ts = Position(
        ticker="MSFT",
        shares=10,
        avg_price=100.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(date=d_entry, shares=10, price=100.0)],
    )
    eng_ts = TuningStrategyEngine(TuningConfig(krw_denominated_stops=True))
    eng_ts._highest_3d_median_krw["MSFT"] = 168_000.0

    orders_ts = eng_ts.get_orders(
        d_ts,
        {"MSFT": pos_ts},
        _make_fms({"MSFT": (8.0, True)}),
        {"MSFT": df_ts.loc[:d_ts]},
        cash_balance=50_000_000.0,
        fx_usdkrw=fx_ts,
    )
    ts_orders = [o for o in orders_ts if o.signal_type == SignalType.SELL and "TRAILING_STOP" in o.reason]
    assert len(ts_orders) == 1
    assert ts_orders[0].quantity == 5
    assert ts_orders[0].execution_price == pytest.approx(156_240.0 / 1300.0)


def test_regime_brake_breadth_sma_half_and_zero():
    """<15% breadth blocks new entries and halves IN budgets (450k/300k); <8 leaders sets IN budgets to 0."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    today = dates[-1]

    # Case A: 100 eligible tickers, 10 leaders (10% < 15%, >= 8) -> BRAKE_HALF
    rows_half = {}
    for i in range(10):
        rows_half[f"L{i:02d}.KS"] = (8.0 if i == 0 else 5.0, True)
    for i in range(90):
        rows_half[f"W{i:02d}.KS"] = (2.0, True)
    fms_half = _make_fms(rows_half)

    data_map = {t: _make_ohlcv(dates, close=50_000.0) for t in rows_half}
    positions = {
        "L00.KS": Position(
            ticker="L00.KS",
            shares=10,
            avg_price=50_000.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=dates[-10], shares=10, price=50_000.0)],
        ),
        "L01.KS": Position(
            ticker="L01.KS",
            shares=10,
            avg_price=50_000.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=dates[-10], shares=10, price=50_000.0)],
        ),
    }

    eng = TuningStrategyEngine(TuningConfig(regime_brake_mode="breadth_sma"))
    orders_half = eng.get_orders(today, positions, fms_half, data_map, cash_balance=50_000_000.0)
    buys_half = {o.ticker: o.target_value for o in orders_half if o.signal_type == SignalType.BUY}

    # Existing IN positions get 50% (450k / 300k), new entries (L02..L09) blocked
    assert buys_half == {"L00.KS": pytest.approx(450_000.0), "L01.KS": pytest.approx(300_000.0)}

    # Case B: only 5 leaders (< 8) -> BRAKE_ZERO (all buys blocked, IN stays HOLD)
    rows_zero = {f"L{i:02d}.KS": (8.0, True) for i in range(5)}
    for i in range(95):
        rows_zero[f"W{i:02d}.KS"] = (2.0, True)
    fms_zero = _make_fms(rows_zero)
    orders_zero = eng.get_orders(today, positions, fms_zero, data_map, cash_balance=50_000_000.0)
    assert not any(o.signal_type == SignalType.BUY for o in orders_zero)
    assert positions["L00.KS"].action == ActionStatus.HOLD


def test_fx_us_slot_cap_blocks_13th_us_allows_kr():
    """When USD/KRW < SMA50 and 12 US IN slots exist, 13th US entry is blocked while KR entry succeeds."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    today = dates[-1]

    # FX series: 1450 for 59 days, drops to 1380 on today (< SMA50 ~1448.6)
    fx_usd = pd.Series(1450.0, index=dates)
    fx_usd.loc[today] = 1380.0

    positions = {}
    data_map = {}
    fms_rows = {}
    for i in range(12):
        t = f"US{i:02d}"
        positions[t] = Position(
            ticker=t,
            shares=10,
            avg_price=50.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=dates[-10], shares=10, price=50.0)],
        )
        data_map[t] = _make_ohlcv(dates, close=50.0)
        fms_rows[t] = (6.0, True)

    # Candidates: 13th US ticker (higher FMS) and 1 KR ticker
    data_map["US13"] = _make_ohlcv(dates, close=50.0)
    fms_rows["US13"] = (9.5, True)
    data_map["005930.KS"] = _make_ohlcv(dates, close=50_000.0)
    fms_rows["005930.KS"] = (9.0, True)

    eng = TuningStrategyEngine(TuningConfig(fx_us_slot_cap=12))
    orders = eng.get_orders(
        today,
        positions,
        _make_fms(fms_rows),
        data_map,
        cash_balance=100_000_000.0,
        fx_usdkrw=fx_usd,
    )
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "US13" not in buy_tickers
    assert "005930.KS" in buy_tickers


def test_dynamic_cap_equity_pct_scales_with_equity():
    """At 600M KRW total equity, dynamic_cap_equity_pct=0.035 expands cap to 21M KRW."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    today = dates[-1]

    # Position cost = 20,500,000 KRW (205 shares * 100k); cash = 579,500,000 -> total equity = 600,000,000
    # Dynamic cap = 600M * 0.035 = 21,000,000 -> remaining = 500,000 (< 900k tier -> clamped to 500,000)
    pos = Position(
        ticker="005930.KS",
        shares=205,
        avg_price=100_000.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(date=dates[-10], shares=205, price=100_000.0)],
    )
    eng = TuningStrategyEngine(
        TuningConfig(max_position_cost_krw=9_000_000.0, dynamic_cap_equity_pct=0.035)
    )
    orders = eng.get_orders(
        today,
        {"005930.KS": pos},
        _make_fms({"005930.KS": (8.5, True)}),
        {"005930.KS": _make_ohlcv(dates, close=100_000.0)},
        cash_balance=579_500_000.0,
    )
    buys = [o for o in orders if o.signal_type == SignalType.BUY]
    assert len(buys) == 1
    assert buys[0].target_value == pytest.approx(500_000.0)
