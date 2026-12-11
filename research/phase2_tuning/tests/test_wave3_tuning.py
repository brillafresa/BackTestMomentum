"""Isolated unit tests for Phase 2 Wave 3 TuningStrategyEngine knobs."""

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


def test_regime_confirm_days_hysteresis():
    """NORMAL->BRAKE fires immediately; BRAKE->NORMAL requires 3 consecutive NORMAL days."""
    dates = pd.bdate_range("2025-01-02", periods=110)
    d0, d1, d2, d3 = dates[-4], dates[-3], dates[-2], dates[-1]

    # Index dips below SMA50 on d0 (triggers BRAKE_HALF immediately), then recovers >= SMA50 on d1, d2, d3
    kr_idx = pd.Series(100.0, index=dates)
    kr_idx.loc[d0] = 90.0
    kr_idx.loc[[d1, d2, d3]] = 105.0

    data_map = {"005930.KS": _make_ohlcv(dates, 50_000.0)}
    fms = _make_fms({"005930.KS": (8.5, True)})

    eng = TuningStrategyEngine(
        TuningConfig(market_index_gate=True, regime_confirm_days=3),
        kr_idx=kr_idx,
    )

    # d0: immediate downturn -> new entry blocked
    o0 = eng.get_orders(d0, {}, fms, data_map, 50_000_000.0)
    assert not any(o.signal_type == SignalType.BUY for o in o0)

    # d1 (1st consecutive NORMAL): still blocked
    o1 = eng.get_orders(d1, {}, fms, data_map, 50_000_000.0)
    assert not any(o.signal_type == SignalType.BUY for o in o1)

    # d2 (2nd consecutive NORMAL): still blocked
    o2 = eng.get_orders(d2, {}, fms, data_map, 50_000_000.0)
    assert not any(o.signal_type == SignalType.BUY for o in o2)

    # d3 (3rd consecutive NORMAL): confirmed -> new entry allowed
    o3 = eng.get_orders(d3, {}, fms, data_map, 50_000_000.0)
    assert any(o.ticker == "005930.KS" and o.signal_type == SignalType.BUY for o in o3)


def test_force_liq_on_cash_shortage_false_prevents_sell_force():
    """When cash=0 and IN < 25, force_liq_on_cash_shortage=False triggers zero SELL_FORCE."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    today = dates[-1]

    # Falling close below EMA midpoint so Group 1 would trigger if cash-shortage force-liq were active
    closes = [100_000.0] * 50 + [90_000.0] * 10
    df = pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1_000_000.0},
        index=dates,
    )
    pos = Position(
        ticker="005930.KS",
        shares=100,
        avg_price=90_000.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(date=dates[0], shares=100, price=90_000.0)],
    )
    fms = _make_fms({"005930.KS": (5.0, True), "000660.KS": (8.5, True)})
    data_map = {"005930.KS": df, "000660.KS": _make_ohlcv(dates, 50_000.0)}

    eng = TuningStrategyEngine(TuningConfig(force_liq_on_cash_shortage=False))
    eng.get_orders(today, {"005930.KS": pos}, fms, data_map, cash_balance=0.0)

    assert pos.is_in
    assert pos.action != ActionStatus.SELL_FORCE


def test_replace_fms_buffer_and_min_holding_days():
    """At IN==25 cap, blocks swap when FMS gap < 2.0 and protects <5-day holdings from SELL_FORCE."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    today = dates[-1]

    # Falling series below midpoint for all IN positions
    closes = [100_000.0] * 50 + [92_000.0] * 10
    df_fall = pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1_000_000.0},
        index=dates,
    )

    positions = {}
    data_map = {}
    fms_rows = {}
    for i in range(25):
        t = f"T{i:02d}.KS"
        # T00 entered only 2 days ago (< 5 days); T01..T24 entered 30 days ago
        entry_dt = dates[-3] if i == 0 else dates[-31]
        positions[t] = Position(
            ticker=t,
            shares=20,
            avg_price=92_000.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=entry_dt, shares=20, price=92_000.0)],
        )
        data_map[t] = df_fall
        # T00 has lowest FMS=4.0 (protected by min_holding_days=5); T01..T24 have FMS=7.0
        fms_rows[t] = (4.0 if i == 0 else 7.0, True)

    # Candidate NEW.KS has FMS=8.5 -> gap vs T01..T24 is 1.5 (< 2.0 buffer) -> no swap!
    data_map["NEW.KS"] = _make_ohlcv(dates, 50_000.0)
    fms_rows["NEW.KS"] = (8.5, True)

    eng = TuningStrategyEngine(
        TuningConfig(
            force_liq_on_cash_shortage=False,
            replace_fms_buffer=2.0,
            min_holding_days_for_force_liq=5,
        )
    )
    eng.get_orders(today, positions, _make_fms(fms_rows), data_map, cash_balance=100_000_000.0)
    assert all(p.is_in for p in positions.values())

    # Now bump NEW.KS to FMS=9.5 -> gap vs T01..T24 is 2.5 (>= 2.0), but T00 still protected (< 5d)!
    fms_rows["NEW.KS"] = (9.5, True)
    eng.get_orders(today, positions, _make_fms(fms_rows), data_map, cash_balance=100_000_000.0)
    assert positions["T00.KS"].is_in  # protected by min_holding_days=5
    assert any(p.action == ActionStatus.SELL_FORCE for t, p in positions.items() if t != "T00.KS")


def test_fast_liquidation_5_days():
    """liquidation_days=5 schedules ceil(start_shares / 5) per day and finishes in 5 sessions."""
    dates = pd.bdate_range("2025-01-02", periods=20)
    df = _make_ohlcv(dates, 100_000.0)  # 100 shares * 100k = 10M (> 1M large pos)
    fms = _make_fms({"005930.KS": (1.0, True)})

    pos = Position(
        ticker="005930.KS",
        shares=100,
        avg_price=100_000.0,
        status=PositionStatus.LIQUIDATING,
        liquidation_start_total_val=10_000_000.0,
        liquidation_start_shares=100,
        liquidation_days_passed=0,
        liquidation_reason="trend_exit",
        lots=[BuyLot(date=dates[0], shares=100, price=100_000.0)],
    )

    eng = TuningStrategyEngine(
        TuningConfig(liquidation_days=5, liquidation_small_daily_krw=1_000_000.0)
    )

    sold = []
    for i in range(5):
        dt = dates[10 + i]
        orders = eng.get_orders(dt, {"005930.KS": pos}, fms, {"005930.KS": df.loc[:dt]}, 50_000_000.0)
        sells = [o for o in orders if o.signal_type == SignalType.SELL]
        assert len(sells) == 1
        assert sells[0].quantity == 20
        sold.append(sells[0].quantity)
        pos.shares -= sells[0].quantity

    assert sum(sold) == 100
    assert pos.shares == 0
