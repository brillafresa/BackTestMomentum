"""
Harness: Step 4.5 ``daily_close_next_open`` + ``force_liq_on_cap`` (opt-in).

- Explicit v1.20.0 kwargs keep golden history bit-identical; ``force_liq_on_cap=True``.
- ``daily_close_next_open``: Close <= avg*0.88 → HARD_STOP with execution_price=None;
  next session Open fill; reconcile must not cancel while ACCUM; no duplicate stack.
- ``force_liq_on_cap=False``: slot-full alone does not force-liq; cash-short still does.

    python -m pytest tests/test_step45_next_open.py -q
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
import pytest

from src.engine.backtester import Backtester
from src.logic.entry_gate import GATE_NONE, EntryGateConfig
from src.logic.strategy import (
    BuyLot,
    LIQ_REASON_FORCE_LIQUIDITY,
    Order,
    Position,
    PositionStatus,
    SignalType,
    StrategyEngine,
)
from tests.harness import FIXTURES, mock_fx, mock_master_list, mock_storage
from tests.harness.legacy_v120 import LEGACY_V120_BACKTESTER_KWARGS

GOLDEN_START = pd.Timestamp("2024-11-01")
GOLDEN_END = pd.Timestamp("2024-12-31")


def _fms(scores: Dict[str, float], tradeable: bool = True) -> pd.DataFrame:
    df = pd.DataFrame({"FMS": scores}).sort_values("FMS", ascending=False)
    df["Tradeable"] = tradeable
    return df


def _ohlcv(closes, *, start="2024-06-03", low=None, open_=None) -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(closes))
    close = pd.Series(closes, index=idx, dtype=float)
    low_s = pd.Series(low if low is not None else closes, index=idx, dtype=float)
    open_s = pd.Series(open_ if open_ is not None else closes, index=idx, dtype=float)
    return pd.DataFrame(
        {
            "Open": open_s,
            "High": close * 1.01,
            "Low": low_s,
            "Close": close,
            "Volume": 1_000_000,
        }
    )


def _golden_view(bt: Backtester) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": r["date"],
                "cash": r["cash"],
                "equity": r["equity"],
                "positions": r["positions"],
                "holdings": ";".join(
                    f"{x['ticker']}:{x['shares']}:{x['status']}" for x in r["holdings"]
                ),
            }
            for r in bt.history
        ]
    )


def _uptrend(n: int = 80, last_close: float | None = None) -> pd.DataFrame:
    closes = [100.0 + i * 0.5 for i in range(n)]
    if last_close is not None:
        closes[-1] = float(last_close)
    return _ohlcv(closes, start="2024-01-02")


def test_legacy_v120_parity_and_force_liq_on_cap_true(tmp_path):
    golden = pd.read_parquet(FIXTURES / "golden" / "backtest_prod_v120_history.parquet")
    usd, jpy, hkd = mock_fx()
    bt = Backtester(
        GOLDEN_START,
        GOLDEN_END,
        storage=mock_storage(),
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs"),
        **LEGACY_V120_BACKTESTER_KWARGS,
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(mock_master_list())
    bt.run()
    pd.testing.assert_frame_equal(_golden_view(bt), golden, check_exact=True)
    assert bt.strategy.force_liq_on_cap is True
    assert bt.strategy.hard_stop_mode == "intraday_low"
    assert bt._fms_meta.get("force_liq_on_cap") is True


def test_daily_close_next_open_emit_and_blocks_same_day_accum():
    eng = StrategyEngine(hard_stop_mode="daily_close_next_open")
    closes = [100.0] * 39 + [87.0]
    lows = [100.0] * 39 + [80.0]
    opens = [100.0] * 39 + [90.0]
    df = _ohlcv(closes, low=lows, open_=opens)
    day = df.index[-1]
    pos = Position(
        "X",
        shares=10,
        avg_price=100.0,
        total_invested=1000.0,
        highest_3d_median=100.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(df.index[0], 100.0, 10)],
    )
    fms = _fms({"X": 8.0})
    orders = eng.get_orders(day, {"X": pos}, fms, {"X": df}, cash_balance=1e9)
    hard = [o for o in orders if "HARD_STOP" in o.reason]
    assert len(hard) == 1
    assert hard[0].execution_price is None
    assert hard[0].quantity == 10
    buys = [o for o in orders if o.signal_type == SignalType.BUY and o.ticker == "X"]
    assert buys == []


def test_daily_close_next_open_ignores_low_only():
    eng = StrategyEngine(hard_stop_mode="daily_close_next_open")
    closes = [100.0] * 39 + [95.0]
    lows = [100.0] * 39 + [50.0]
    opens = [100.0] * 39 + [90.0]
    df = _ohlcv(closes, low=lows, open_=opens)
    day = df.index[-1]
    pos = Position(
        "X",
        shares=10,
        avg_price=100.0,
        total_invested=1000.0,
        highest_3d_median=100.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(df.index[0], 100.0, 10)],
    )
    orders = eng.get_orders(day, {"X": pos}, _fms({"X": 5.0}), {"X": df}, cash_balance=1e9)
    assert [o for o in orders if "HARD_STOP" in o.reason] == []


class _MemStorage:
    def __init__(self, frames: Dict[str, pd.DataFrame]):
        self.frames = frames

    def load_data(self, t):
        return self.frames.get(t)

    def exists(self, t):
        return t in self.frames


def test_next_open_fill_survives_reconcile():
    """Day T queues HARD_STOP; reconcile keeps it; Day T+1 Open fills."""
    idx = pd.bdate_range("2024-06-03", periods=45)
    # Day -2 close ok; Day -1 (T) close breaches; Day 0 (T+1) open = 85
    closes = [100.0] * 43 + [87.0, 86.0]
    opens = [100.0] * 43 + [95.0, 85.0]
    lows = [100.0] * 43 + [80.0, 84.0]
    df = pd.DataFrame(
        {
            "Open": opens,
            "High": [c * 1.01 for c in closes],
            "Low": lows,
            "Close": closes,
            "Volume": [1e6] * 45,
        },
        index=idx,
    )
    day_t = idx[-2]
    day_t1 = idx[-1]
    storage = _MemStorage({"X": df})
    bt = Backtester(
        day_t,
        day_t1,
        initial_capital=1e9,
        storage=storage,
        seed_symbols=[],
        write_snapshots=False,
        write_state=False,
        hard_stop_mode="daily_close_next_open",
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
        log_dir="logs_unused",
        strategy_preset="legacy_v125",
    )
    bt.positions["X"] = Position(
        "X",
        shares=10,
        avg_price=100.0,
        total_invested=1000.0,
        highest_3d_median=100.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(idx[0], 100.0, 10)],
    )
    # US tickers need a USDKRW series; refuse 1:1 fallback would skip the fill.
    fx = pd.Series(1300.0, index=idx)
    bt._fx_usdkrw, bt._fx_jpykrw, bt._fx_hkdkrw = fx, fx, fx
    # Simulate one decision day without full run loop.
    data_map = {"X": df[df.index <= day_t]}
    fms = _fms({"X": 5.0})
    orders = bt.strategy.get_orders(day_t, bt.positions, fms, data_map, cash_balance=1e9)
    hard = [o for o in orders if "HARD_STOP" in o.reason]
    assert hard and hard[0].execution_price is None
    bt._enqueue_next_open(hard)
    bt._reconcile_pending_with_positions()
    assert len(bt._pending_orders) == 1
    assert "HARD_STOP" in bt._pending_orders[0].reason
    # Next day fill
    n = bt._try_fill_pending(day_t1)
    assert n == 1
    assert "X" not in bt.positions
    sells = [f for f in bt.fills if f["side"] == "SELL"]
    assert len(sells) == 1
    assert sells[0]["price"] == pytest.approx(85.0)


def test_next_open_hard_stop_no_duplicate_stack():
    bt = Backtester(
        pd.Timestamp("2024-06-03"),
        pd.Timestamp("2024-06-04"),
        seed_symbols=[],
        write_snapshots=False,
        write_state=False,
        hard_stop_mode="daily_close_next_open",
        log_dir="logs_unused",
        strategy_preset="legacy_v125",
    )
    o1 = Order("X", SignalType.SELL, 10, reason="HARD_STOP_m", execution_price=None)
    o2 = Order("X", SignalType.SELL, 10, reason="HARD_STOP_m", execution_price=None)
    bt._enqueue_next_open([o1])
    bt._enqueue_next_open([o2])
    assert len([p for p in bt._pending_orders if p.ticker == "X"]) == 1


def test_force_liq_on_cap_false_skips_slot_full_force_liq():
    """Full slots + ample cash → no force_liquidity; new entry blocked; held can ACCUM."""
    eng = StrategyEngine(
        max_positions=1,
        force_liq_on_cap=False,
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
    )
    n = 80
    day = _uptrend(n).index[-1]
    scores = {f"U{i}": float(200 - i) for i in range(1, 20)}
    scores["HELD"] = 50.0
    scores["ENTER"] = 60.0
    fms = _fms(scores)
    held_df = _uptrend(n, last_close=140.0)
    enter_df = _uptrend(n, last_close=150.0)
    data_map = {"HELD": held_df, "ENTER": enter_df}
    for t in scores:
        if t not in data_map:
            data_map[t] = held_df.copy()
    held = Position(
        "HELD",
        shares=10,
        avg_price=100.0,
        total_invested=1000.0,
        highest_3d_median=140.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(held_df.index[0], 100.0, 10)],
    )
    orders = eng.get_orders(
        day, {"HELD": held}, fms, data_map, cash_balance=1e9
    )
    assert held.liquidation_reason != LIQ_REASON_FORCE_LIQUIDITY
    assert held.status == PositionStatus.ACCUMULATING
    assert not any(o.ticker == "ENTER" and o.signal_type == SignalType.BUY for o in orders)
    assert any(o.ticker == "HELD" and o.signal_type == SignalType.BUY for o in orders)


def test_force_liq_on_cap_false_still_force_liq_on_short_cash():
    eng = StrategyEngine(
        max_positions=100,
        force_liq_on_cap=False,
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
        accum_high_krw=5_000_000.0,
        accum_mid_krw=5_000_000.0,
    )
    n = 80
    day = _uptrend(n).index[-1]
    # Many ACCUM names needing large budgets → cash short.
    scores = {f"A{i}": 20.0 - i * 0.1 for i in range(10)}
    fms = _fms(scores)
    positions = {}
    data_map = {}
    df = _uptrend(n, last_close=150.0)
    for t in scores:
        data_map[t] = df
        positions[t] = Position(
            t,
            shares=100,
            avg_price=100.0,
            total_invested=10_000.0,
            highest_3d_median=150.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(df.index[0], 100.0, 100)],
        )
    eng.get_orders(day, positions, fms, data_map, cash_balance=100_000.0)
    forced = [
        p for p in positions.values() if p.liquidation_reason == LIQ_REASON_FORCE_LIQUIDITY
    ]
    assert forced, "cash shortage must still force-liquidate when force_liq_on_cap=False"
