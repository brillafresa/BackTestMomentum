"""AVG_COST vs FIFO lot accounting."""

from __future__ import annotations

import pandas as pd
import pytest

from research.trailing_rearm.backtester_avg_cost import AvgCostBacktester
from src.engine.backtester import Backtester
from src.logic.strategy import BuyLot, Order, Position, SignalType


def _fx(dates):
    return pd.Series(1.0, index=pd.DatetimeIndex(dates))


def _bt(cls, tmp_path, dates):
    start, end = dates[0], dates[-1]
    fx = _fx(dates)
    bt = cls(
        start,
        end,
        initial_capital=10_000_000.0,
        storage=None,
        fx_usdkrw=fx,
        fx_jpykrw=fx,
        fx_hkdkrw=fx,
        seed_symbols=[],
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs"),
        strategy_preset="legacy_v125",
    )
    bt._fx_usdkrw = fx
    bt._fx_jpykrw = fx
    bt._fx_hkdkrw = fx
    return bt


def _seed_two_lots(bt, d0, d1):
    p = Position("AAA")
    p.lots = [BuyLot(d0, 100.0, 10), BuyLot(d1, 130.0, 10)]
    p.shares = 20
    p.total_invested = 100.0 * 10 + 130.0 * 10
    p.avg_price = p.total_invested / p.shares
    p.enter_in()
    bt.positions["AAA"] = p
    bt.cash = 1_000_000.0
    return p


def test_avg_cost_partial_sell_keeps_avg_and_first_entry(tmp_path):
    dates = pd.bdate_range("2024-05-01", periods=5)
    bt = _bt(AvgCostBacktester, tmp_path, dates)
    p = _seed_two_lots(bt, dates[0], dates[1])
    first = dates[0]
    avg_before = float(p.avg_price)
    order = Order("AAA", SignalType.SELL, 10, reason="TRAILING_STOP_HALF_m", execution_price=120.0)
    bt.execute_orders([order], dates[2])
    p2 = bt.positions["AAA"]
    assert p2.shares == 10
    assert p2.avg_price == pytest.approx(avg_before)
    assert len(p2.lots) == 1
    assert pd.Timestamp(p2.lots[0].date).normalize() == pd.Timestamp(first).normalize()
    assert p2.lots[0].price == pytest.approx(avg_before)
    assert p2.total_invested == pytest.approx(avg_before * 10)


def test_avg_cost_later_buy_updates_weighted_average(tmp_path):
    dates = pd.bdate_range("2024-05-01", periods=6)
    bt = _bt(AvgCostBacktester, tmp_path, dates)
    p = _seed_two_lots(bt, dates[0], dates[1])
    bt.execute_orders(
        [Order("AAA", SignalType.SELL, 10, reason="TRAILING_STOP_HALF_m", execution_price=120.0)],
        dates[2],
    )
    avg_after_sell = float(bt.positions["AAA"].avg_price)
    bt.execute_orders(
        [Order("AAA", SignalType.BUY, 10, reason="ACCUM", execution_price=150.0)],
        dates[3],
    )
    p2 = bt.positions["AAA"]
    expected = (avg_after_sell * 10 + 150.0 * 10) / 20
    assert p2.shares == 20
    assert p2.avg_price == pytest.approx(expected)


def test_fifo_partial_sell_consumes_oldest_lot_and_recomputes_avg(tmp_path):
    dates = pd.bdate_range("2024-05-01", periods=5)
    bt = _bt(Backtester, tmp_path, dates)
    p = _seed_two_lots(bt, dates[0], dates[1])
    bt.execute_orders(
        [Order("AAA", SignalType.SELL, 10, reason="TRAILING_STOP_HALF_m", execution_price=120.0)],
        dates[2],
    )
    p2 = bt.positions["AAA"]
    assert p2.shares == 10
    assert len(p2.lots) == 1
    assert p2.lots[0].price == pytest.approx(130.0)
    assert p2.avg_price == pytest.approx(130.0)
    assert pd.Timestamp(p2.lots[0].date).normalize() == pd.Timestamp(dates[1]).normalize()
