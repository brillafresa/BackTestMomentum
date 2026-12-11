"""Isolated unit tests for Phase 2 Wave 2.5 TuningStrategyEngine knobs."""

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


def test_breadth_trend_normal_half_and_zero():
    """breadth_trend transitions cleanly between NORMAL, BRAKE_HALF, and BRAKE_ZERO."""
    dates = pd.bdate_range("2025-01-02", periods=65)

    def _fms_with_n_leaders(n_leaders: int, n_total: int = 500) -> pd.DataFrame:
        rows = {}
        for i in range(n_leaders):
            rows[f"L{i:03d}.KS"] = (8.0 if i == 0 else 5.0, True)
        for i in range(n_total - n_leaders):
            rows[f"W{i:03d}.KS"] = (2.0, True)
        return _make_fms(rows)

    eng = TuningStrategyEngine(
        TuningConfig(
            regime_brake_mode="breadth_trend",
            min_breadth_ratio_floor=0.030,
            min_breadth_count=15,
        )
    )
    # Seed 10 prior days at 10% breadth (MA60 ~ 10%)
    eng._breadth_history = [0.10] * 10
    eng._last_breadth_date = dates[-4]

    data_map = {f"L{i:03d}.KS": _make_ohlcv(dates, 50_000.0) for i in range(60)}
    pos = {
        "L000.KS": Position(
            ticker="L000.KS",
            shares=10,
            avg_price=50_000.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=dates[-10], shares=10, price=50_000.0)],
        )
    }

    # Day 1: 60/500 = 12% (>= 10% MA60 and >= 3.0% floor) -> NORMAL (900k + new entries allowed)
    o_norm = eng.get_orders(dates[-3], pos, _fms_with_n_leaders(60), data_map, 50_000_000.0)
    buys_norm = {o.ticker: o.target_value for o in o_norm if o.signal_type == SignalType.BUY}
    assert buys_norm["L000.KS"] == pytest.approx(900_000.0)
    assert len(buys_norm) > 1  # new entries admitted

    # Day 2: 20/500 = 4% (>= 3.0% floor, >= 15 count, but MA5 drops below MA60) -> BRAKE_HALF
    eng._breadth_history = [0.10] * 10 + [0.04] * 4
    eng._last_breadth_date = dates[-3]
    o_half = eng.get_orders(dates[-2], pos, _fms_with_n_leaders(20), data_map, 50_000_000.0)
    buys_half = {o.ticker: o.target_value for o in o_half if o.signal_type == SignalType.BUY}
    assert buys_half == {"L000.KS": pytest.approx(450_000.0)}  # 50% existing, 0 new entries

    # Day 3: 10/500 = 2% (< 3.0% floor AND MA5 < MA60) -> BRAKE_ZERO
    o_zero = eng.get_orders(dates[-1], pos, _fms_with_n_leaders(10), data_map, 50_000_000.0)
    assert not any(o.signal_type == SignalType.BUY for o in o_zero)
    assert pos["L000.KS"].action == ActionStatus.HOLD


def test_market_index_gate_us_and_kr_independent():
    """US < SMA100 blocks US buys while KR >= SMA50 buys normally at 100%."""
    dates = pd.bdate_range("2025-01-02", periods=110)
    today = dates[-1]

    # VOO_KRW drops sharply below SMA100 on today; 102110.KS rises above SMA50
    voo_krw = pd.Series(100.0, index=dates)
    voo_krw.loc[today] = 80.0
    kr_idx = pd.Series(100.0, index=dates)
    kr_idx.loc[today] = 110.0

    data_map = {
        "AAPL": _make_ohlcv(dates, 100.0),
        "MSFT": _make_ohlcv(dates, 100.0),
        "005930.KS": _make_ohlcv(dates, 50_000.0),
        "000660.KS": _make_ohlcv(dates, 50_000.0),
    }
    fms = _make_fms(
        {
            "AAPL": (8.5, True),
            "MSFT": (8.2, True),
            "005930.KS": (8.4, True),
            "000660.KS": (8.1, True),
        }
    )
    positions = {
        "AAPL": Position(
            ticker="AAPL",
            shares=10,
            avg_price=100.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=dates[-10], shares=10, price=100.0)],
        ),
        "005930.KS": Position(
            ticker="005930.KS",
            shares=10,
            avg_price=50_000.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=dates[-10], shares=10, price=50_000.0)],
        ),
    }

    eng = TuningStrategyEngine(
        TuningConfig(market_index_gate=True),
        voo_krw=voo_krw,
        kr_idx=kr_idx,
    )
    orders = eng.get_orders(
        today,
        positions,
        fms,
        data_map,
        cash_balance=50_000_000.0,
        fx_usdkrw=pd.Series(1400.0, index=dates),
    )
    buys = {o.ticker: o.target_value for o in orders if o.signal_type == SignalType.BUY}

    # US existing (AAPL) and US new (MSFT) both blocked; KR existing & KR new buy at 900k
    assert "AAPL" not in buys
    assert "MSFT" not in buys
    assert buys["005930.KS"] == pytest.approx(900_000.0)
    assert buys["000660.KS"] == pytest.approx(900_000.0)


def test_dynamic_budget_equity_pct_and_price_cap():
    """Dynamic budget scales with equity (600M -> 2.1M high / 1.38M mid) and +90k price cap tracks scaled budget."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    today = dates[-1]

    # Total equity = 600,000,000 -> high = 2,100,000, mid = 1,380,000
    # HIGH.KS price = 2,150,000 passes 2,100,000 + 90,000 (would fail fixed 900k + 90k!)
    data_map = {
        "HIGH.KS": _make_ohlcv(dates, 2_150_000.0),
        "MID.KS": _make_ohlcv(dates, 100_000.0),
    }
    fms = _make_fms({"HIGH.KS": (8.0, True), "MID.KS": (5.0, True)})

    eng = TuningStrategyEngine(
        TuningConfig(
            dynamic_budget_equity_pct=(0.0035, 0.0023),
            dynamic_cap_equity_pct=0.040,
            max_position_cost_krw=9_000_000.0,
        )
    )
    orders = eng.get_orders(today, {}, fms, data_map, cash_balance=600_000_000.0)
    buys = {o.ticker: o.target_value for o in orders if o.signal_type == SignalType.BUY}
    assert buys["HIGH.KS"] == pytest.approx(2_100_000.0)
    assert buys["MID.KS"] == pytest.approx(1_380_000.0)
