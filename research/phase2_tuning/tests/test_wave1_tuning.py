"""Isolated unit tests for Phase 2 Wave 1 TuningStrategyEngine."""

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
    StrategyEngine,
)


def _make_ohlcv(
    dates: pd.DatetimeIndex,
    close: float = 100_000.0,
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


def test_default_config_zero_regression():
    """Default TuningConfig() produces identical orders to v1.25.0 StrategyEngine."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    today = dates[-1]

    data_map = {
        "005930.KS": _make_ohlcv(dates, close=50_000.0),
        "0700.HK": _make_ohlcv(dates, close=300.0),
        "AAPL": _make_ohlcv(dates, close=150.0),
    }
    fms = _make_fms(
        {
            "005930.KS": (8.2, True),
            "0700.HK": (7.8, True),
            "AAPL": (5.0, True),
        }
    )

    pos_prod = {
        "005930.KS": Position(
            ticker="005930.KS",
            shares=10,
            avg_price=50_000.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=dates[-10], shares=10, price=50_000.0)],
        )
    }
    pos_tune = {
        "005930.KS": Position(
            ticker="005930.KS",
            shares=10,
            avg_price=50_000.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=dates[-10], shares=10, price=50_000.0)],
        )
    }

    prod = StrategyEngine()
    tune = TuningStrategyEngine(TuningConfig())

    o_prod = prod.get_orders(today, pos_prod, fms, data_map, cash_balance=50_000_000.0)
    o_tune = tune.get_orders(today, pos_tune, fms, data_map, cash_balance=50_000_000.0)

    assert [(o.ticker, o.signal_type, o.quantity, o.target_value) for o in o_tune] == [
        (o.ticker, o.signal_type, o.quantity, o.target_value) for o in o_prod
    ]


def test_exclude_markets_blocks_hk_entry_and_accum():
    """exclude_markets=('.HK',) blocks .HK new entries, readmits, and accum buys."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    today = dates[-1]

    data_map = {
        "0700.HK": _make_ohlcv(dates, close=50.0),
        "9988.HK": _make_ohlcv(dates, close=50.0),
        "005930.KS": _make_ohlcv(dates, close=50_000.0),
    }
    fms = _make_fms(
        {
            "0700.HK": (9.0, True),
            "9988.HK": (8.5, True),
            "005930.KS": (8.0, True),
        }
    )
    positions = {
        "9988.HK": Position(
            ticker="9988.HK",
            shares=10,
            avg_price=50.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=dates[-5], shares=10, price=50.0)],
        )
    }

    eng = TuningStrategyEngine(TuningConfig(exclude_markets=(".HK",)))
    orders = eng.get_orders(today, positions, fms, data_map, cash_balance=50_000_000.0)

    buy_tickers = [o.ticker for o in orders if o.signal_type == SignalType.BUY]
    assert "0700.HK" not in buy_tickers
    assert "9988.HK" not in buy_tickers
    assert "005930.KS" in buy_tickers
    assert positions["9988.HK"].action == ActionStatus.HOLD


def test_no_rebuy_after_trailing_and_reset_on_watch():
    """After a 50% trailing stop, ticker stays IN/HOLD even at FMS>=7.5 until WATCH reset."""
    dates = pd.bdate_range("2025-01-02", periods=20)
    d_entry = dates[5]
    d_trail = dates[15]
    d_next = dates[16]
    d_watch = dates[17]
    d_reenter = dates[18]

    # Build OHLCV: avg=100k, prior 3d median=120k (>=107k), d_trail Low=110k (<= 120k*0.93=111.6k)
    df = _make_ohlcv(dates, close=120_000.0)
    df.loc[d_trail, "Low"] = 110_000.0
    df.loc[d_trail, "Close"] = 115_000.0

    fms = _make_fms({"005930.KS": (8.5, True)})
    eng = TuningStrategyEngine(TuningConfig(no_rebuy_after_trailing=True))

    pos = Position(
        ticker="005930.KS",
        shares=20,
        avg_price=100_000.0,
        status=PositionStatus.ACCUMULATING,
        highest_3d_median=120_000.0,
        lots=[BuyLot(date=d_entry, shares=20, price=100_000.0)],
    )
    positions = {"005930.KS": pos}

    # Day 1: Trailing stop fires (50% sell)
    orders_1 = eng.get_orders(d_trail, positions, fms, {"005930.KS": df.loc[:d_trail]}, 50_000_000.0)
    assert any(o.signal_type == SignalType.SELL and "TRAILING_STOP" in o.reason for o in orders_1)
    assert "005930.KS" in eng._trailing_triggered

    # Simulate 50% fill
    pos.shares = 10

    # Day 2: FMS=8.5, no stop breach -> must stay IN/HOLD (no BUY)
    orders_2 = eng.get_orders(d_next, positions, fms, {"005930.KS": df.loc[:d_next]}, 50_000_000.0)
    assert not any(o.ticker == "005930.KS" and o.signal_type == SignalType.BUY for o in orders_2)
    assert pos.action == ActionStatus.HOLD

    # Day 3: Full exit (WATCH) -> ticker removed from positions; flag resets
    positions.clear()
    eng.get_orders(d_watch, positions, fms, {"005930.KS": df.loc[:d_watch]}, 50_000_000.0)
    assert "005930.KS" not in eng._trailing_triggered

    # Day 4: Future re-entry is allowed again
    orders_4 = eng.get_orders(d_reenter, positions, fms, {"005930.KS": df.loc[:d_reenter]}, 50_000_000.0)
    assert any(o.ticker == "005930.KS" and o.signal_type == SignalType.BUY for o in orders_4)


def test_max_position_cost_krw_cap_and_clamping():
    """Stops buying at cap, clamps remaining room accurately, and skips if < 1 share."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    today = dates[-1]
    fms = _make_fms({"005930.KS": (8.0, True)})  # 900k tier

    eng = TuningStrategyEngine(TuningConfig(max_position_cost_krw=9_000_000.0))

    # Case A: cost = 9,000,000 -> blocked (IN/HOLD)
    pos_full = Position(
        ticker="005930.KS",
        shares=90,
        avg_price=100_000.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(date=dates[-5], shares=90, price=100_000.0)],
    )
    orders_a = eng.get_orders(
        today,
        {"005930.KS": pos_full},
        fms,
        {"005930.KS": _make_ohlcv(dates, close=100_000.0)},
        50_000_000.0,
    )
    assert not any(o.signal_type == SignalType.BUY for o in orders_a)
    assert pos_full.action == ActionStatus.HOLD

    # Case B: cost = 8,600,000 -> remaining = 400,000 < 900,000; px=100k <= 400k -> clamped to 400,000
    pos_room = Position(
        ticker="005930.KS",
        shares=86,
        avg_price=100_000.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(date=dates[-5], shares=86, price=100_000.0)],
    )
    orders_b = eng.get_orders(
        today,
        {"005930.KS": pos_room},
        fms,
        {"005930.KS": _make_ohlcv(dates, close=100_000.0)},
        50_000_000.0,
    )
    buys_b = [o for o in orders_b if o.signal_type == SignalType.BUY]
    assert len(buys_b) == 1
    assert buys_b[0].target_value == pytest.approx(400_000.0)

    # Case C: cost = 8,950,000 -> remaining = 50,000 < 1 share (100k) -> skip BUY (IN/HOLD)
    pos_tiny = Position(
        ticker="005930.KS",
        shares=89,
        avg_price=100_561.8,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(date=dates[-5], shares=89, price=100_561.8)],
    )
    orders_c = eng.get_orders(
        today,
        {"005930.KS": pos_tiny},
        fms,
        {"005930.KS": _make_ohlcv(dates, close=100_000.0)},
        50_000_000.0,
    )
    assert not any(o.signal_type == SignalType.BUY for o in orders_c)
    assert pos_tiny.action == ActionStatus.HOLD


def test_front_load_buy_count_price_cap_and_initial_snapshot():
    """Front-load transitions 2700k->900k after 2 buys, respects budget+90k cap, and skips snapshot holdings."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    d1, d2, d3 = dates[-3], dates[-2], dates[-1]

    cfg = TuningConfig(
        front_load_buy_count=2,
        front_load_high_krw=2_700_000.0,
        front_load_mid_krw=1_800_000.0,
    )
    eng = TuningStrategyEngine(cfg)

    # Snapshot holding already present on day 1 -> should immediately use standard 900k
    snap_pos = Position(
        ticker="SNAP.KS",
        shares=10,
        avg_price=50_000.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(date=dates[0], shares=10, price=50_000.0)],
    )
    positions: dict[str, Position] = {"SNAP.KS": snap_pos}

    # NEW.KS price = 2,750,000 (passes 2,700,000 + 90,000 cap on buy 1 & 2, fails 900,000 + 90,000 on buy 3)
    data_map = {
        "SNAP.KS": _make_ohlcv(dates, close=50_000.0),
        "NEW.KS": _make_ohlcv(dates, close=2_750_000.0),
    }
    fms = _make_fms({"SNAP.KS": (8.0, True), "NEW.KS": (8.5, True)})

    # Buy #1 (buy_count=0 < 2 -> 2,700,000; SNAP.KS -> 900,000)
    o1 = {o.ticker: o for o in eng.get_orders(d1, positions, fms, data_map, 50_000_000.0) if o.signal_type == SignalType.BUY}
    assert o1["SNAP.KS"].target_value == pytest.approx(900_000.0)
    assert o1["NEW.KS"].target_value == pytest.approx(2_700_000.0)

    # Record Buy #1 fill
    positions["NEW.KS"] = Position(
        ticker="NEW.KS",
        shares=1,
        avg_price=2_750_000.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(date=d1, shares=1, price=2_750_000.0)],
    )

    # Buy #2 (buy_count=1 < 2 -> 2,700,000)
    o2 = {o.ticker: o for o in eng.get_orders(d2, positions, fms, data_map, 50_000_000.0) if o.signal_type == SignalType.BUY}
    assert o2["NEW.KS"].target_value == pytest.approx(2_700_000.0)

    # Record Buy #2 fill
    positions["NEW.KS"].shares = 2
    positions["NEW.KS"].lots.append(BuyLot(date=d2, shares=1, price=2_750_000.0))

    # Buy #3 (buy_count=2 >= 2 -> standard 900,000; px=2,750,000 > 990,000 -> IN/HOLD)
    o3 = {o.ticker: o for o in eng.get_orders(d3, positions, fms, data_map, 50_000_000.0) if o.signal_type == SignalType.BUY}
    assert "NEW.KS" not in o3
    assert positions["NEW.KS"].action == ActionStatus.HOLD

    # With affordable price on Buy #3 -> standard 900,000
    positions["NEW.KS"].avg_price = 100_000.0
    data_map["NEW.KS"] = _make_ohlcv(dates, close=100_000.0)
    o3_ok = {o.ticker: o for o in eng.get_orders(d3, positions, fms, data_map, 50_000_000.0) if o.signal_type == SignalType.BUY}
    assert o3_ok["NEW.KS"].target_value == pytest.approx(900_000.0)
