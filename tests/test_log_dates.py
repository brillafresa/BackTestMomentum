"""Monitoring-log contract (v1.16.2): execution messages carry the simulation date.

Purpose:
    Wall-clock log timestamps are not market dates, so repeated Trailing Stop
    lines for one ticker looked like duplicates. Every order-execution log line
    must show ``[YYYY-MM-DD]`` of the simulated session (same style as the
    ``[date] Equity`` line).

How to run:
    python -m pytest tests/test_log_dates.py -q
"""

from __future__ import annotations

import logging

import pandas as pd

from src.engine.backtester import Backtester
from src.logic.entry_gate import GATE_NONE, EntryGateConfig
from src.logic.strategy import (
    BuyLot,
    Order,
    Position,
    PositionStatus,
    SignalType,
)
from tests.test_backtest_validity import MemStorage, _ohlcv


def _backtester(df: pd.DataFrame, ticker: str, cash: float) -> Backtester:
    day = df.index[-1]
    return Backtester(
        start_date=day,
        end_date=day,
        initial_capital=cash,
        storage=MemStorage({ticker: df}),
        seed_symbols=[],
        write_snapshots=False,
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
        strategy_preset="legacy_v125",
    )


def test_trailing_stop_half_log_shows_simulation_date(caplog) -> None:
    df = _ohlcv([100.0] * 60, start="2024-06-03")
    day = df.index[-1]
    bt = _backtester(df, "TRL.KS", 1e9)
    bt.positions["TRL.KS"] = Position(
        "TRL.KS",
        shares=100,
        avg_price=50.0,
        total_invested=5000.0,
        highest_3d_median=120.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(df.index[0], 50.0, 100)],
    )
    order = Order(
        "TRL.KS",
        SignalType.SELL,
        50,
        reason="TRAILING_STOP_HALF_m",
        execution_price=100.0,
        reference_3d_median=110.0,
    )
    bt.reset_daily_events()
    with caplog.at_level(logging.INFO, logger="src.engine.backtester"):
        bt.execute_orders([order], day)

    msgs = [r.getMessage() for r in caplog.records if "Trailing Stop Half" in r.getMessage()]
    assert len(msgs) == 1
    assert f"[{day.date()}]" in msgs[0]
    assert "TRL.KS" in msgs[0]
    assert "High Watermark Reset to: 110.00" in msgs[0]


def test_hard_stop_log_shows_simulation_date(caplog) -> None:
    df = _ohlcv([100.0] * 60, start="2024-06-03")
    day = df.index[-1]
    bt = _backtester(df, "HRD.KS", 1e9)
    bt.positions["HRD.KS"] = Position(
        "HRD.KS",
        shares=10,
        avg_price=100.0,
        total_invested=1000.0,
        highest_3d_median=100.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(df.index[0], 100.0, 10)],
    )
    order = Order(
        "HRD.KS",
        SignalType.SELL,
        10,
        reason="HARD_STOP_m",
        execution_price=88.0,
    )
    bt.reset_daily_events()
    with caplog.at_level(logging.INFO, logger="src.engine.backtester"):
        bt.execute_orders([order], day)

    msgs = [r.getMessage() for r in caplog.records if "Hard Stop" in r.getMessage()]
    assert len(msgs) == 1
    assert f"[{day.date()}]" in msgs[0]
    assert "HRD.KS" in msgs[0]
    assert "sold 10 @ 88.00" in msgs[0]
    assert "HRD.KS" not in bt.positions


def test_insufficient_cash_warning_shows_simulation_date(caplog) -> None:
    df = _ohlcv([100.0] * 60, start="2024-06-03")
    day = df.index[-1]
    bt = _backtester(df, "POOR.KS", 1.0)
    bt.cash = 1.0
    order = Order("POOR.KS", SignalType.BUY, 10, reason="NEW", target_value=1e6)
    with caplog.at_level(logging.WARNING, logger="src.engine.backtester"):
        bt.execute_orders([order], day)

    msgs = [r.getMessage() for r in caplog.records if "Insufficient cash" in r.getMessage()]
    assert msgs, "expected an insufficient-cash warning"
    assert f"[{day.date()}]" in msgs[0]


def test_trailing_full_exit_logs_and_closes_position(caplog) -> None:
    df = _ohlcv([100.0] * 60, start="2024-06-03")
    day = df.index[-1]
    bt = _backtester(df, "ONE.KS", 1e9)
    bt.positions["ONE.KS"] = Position(
        "ONE.KS",
        shares=1,
        avg_price=50.0,
        total_invested=50.0,
        highest_3d_median=120.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(df.index[0], 50.0, 1)],
    )
    order = Order(
        "ONE.KS",
        SignalType.SELL,
        1,
        reason="TRAILING_STOP_HALF_m",
        execution_price=100.0,
        reference_3d_median=110.0,
    )
    bt.reset_daily_events()
    with caplog.at_level(logging.INFO, logger="src.engine.backtester"):
        bt.execute_orders([order], day)

    msgs = [r.getMessage() for r in caplog.records if "Trailing Stop Exit" in r.getMessage()]
    assert len(msgs) == 1
    assert f"[{day.date()}]" in msgs[0]
    assert "ONE.KS" in msgs[0]
    assert "ONE.KS" not in bt.positions


def test_liquidation_sell_logs_partial_then_close(caplog) -> None:
    df = _ohlcv([100.0] * 60, start="2024-06-03")
    day = df.index[-1]
    bt = _backtester(df, "LIQ.KS", 1e9)
    bt.positions["LIQ.KS"] = Position(
        "LIQ.KS",
        shares=10,
        avg_price=100.0,
        total_invested=1000.0,
        status=PositionStatus.LIQUIDATING,
        lots=[BuyLot(df.index[0], 100.0, 10)],
        liquidation_reason="trend_exit",
    )
    bt.reset_daily_events()
    with caplog.at_level(logging.INFO, logger="src.engine.backtester"):
        bt.execute_orders([Order("LIQ.KS", SignalType.SELL, 4)], day)
        bt.execute_orders([Order("LIQ.KS", SignalType.SELL, 6)], day)

    msgs = [r.getMessage() for r in caplog.records if "Liquidation Sell" in r.getMessage()]
    assert len(msgs) == 2
    assert all(f"[{day.date()}]" in m and "LIQ.KS" in m for m in msgs)
    assert "4" in msgs[0] and "6 left" in msgs[0]
    assert "0 left" in msgs[1] and "closed" in msgs[1]
    assert "LIQ.KS" not in bt.positions


def test_buy_fill_logs_date_qty_and_amount(caplog) -> None:
    df = _ohlcv([100.0] * 60, start="2024-06-03")
    day = df.index[-1]
    bt = _backtester(df, "BUY.KS", 1e9)
    bt.reset_daily_events()
    with caplog.at_level(logging.INFO, logger="src.engine.backtester"):
        bt.execute_orders(
            [Order("BUY.KS", SignalType.BUY, 0, reason="NEW", target_value=500_000.0)],
            day,
        )

    msgs = [r.getMessage() for r in caplog.records if "Bought" in r.getMessage()]
    assert len(msgs) == 1
    assert f"[{day.date()}]" in msgs[0]
    assert "BUY.KS" in msgs[0]
    assert "KRW" in msgs[0]


def test_status_change_logs_liquidation_start_and_rescue(caplog) -> None:
    df = _ohlcv([100.0] * 60, start="2024-06-03")
    day = df.index[-1]
    bt = _backtester(df, "A.KS", 1e9)
    bt.positions["A.KS"] = Position(
        "A.KS", shares=5, avg_price=100.0, total_invested=500.0,
        status=PositionStatus.LIQUIDATING, newly_liquidating=True,
        liquidation_reason="trend_exit",
    )
    bt.positions["B.KS"] = Position(
        "B.KS", shares=5, avg_price=100.0, total_invested=500.0,
        status=PositionStatus.ACCUMULATING,
    )
    prev = {"A.KS": PositionStatus.ACCUMULATING, "B.KS": PositionStatus.LIQUIDATING}
    with caplog.at_level(logging.INFO, logger="src.engine.backtester"):
        bt._log_status_changes(day, prev)

    msgs = [r.getMessage() for r in caplog.records]
    started = [m for m in msgs if "Liquidation started" in m]
    rescued = [m for m in msgs if "Rescued" in m]
    assert len(started) == 1 and "A.KS" in started[0] and "trend_exit" in started[0]
    assert len(rescued) == 1 and "B.KS" in rescued[0]
    assert all(f"[{day.date()}]" in m for m in started + rescued)


def test_no_price_warning_uses_date_only_format(caplog) -> None:
    df = _ohlcv([100.0] * 60, start="2024-06-03")
    bt = _backtester(df, "NOP.KS", 1e9)
    missing_day = df.index[-1] + pd.Timedelta(days=10)  # no session bar
    with caplog.at_level(logging.WARNING, logger="src.engine.backtester"):
        bt.execute_orders(
            [Order("NOP.KS", SignalType.BUY, 0, reason="NEW", target_value=1e6)],
            missing_day,
        )

    msgs = [r.getMessage() for r in caplog.records if "No price" in r.getMessage()]
    assert msgs
    assert f"[{missing_day.date()}]" in msgs[0]
    assert "00:00:00" not in msgs[0]
