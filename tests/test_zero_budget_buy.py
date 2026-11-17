"""
Isolation harness: zero ACCUM budget must not buy (even 1 share).

Bug (pre-v1.13.12)
------------------
Order generation could emit BUY with ``target_value=0`` when cohort median
recomputed after ``potential_buys`` admission. Fill logic then treated
``qty = int(0 / price) == 0`` as the +90k single-share exception, so any name
with Open ≤ 90,000 KRW bought **1 share** (dashboard showed sub-100k fills).

Contract
--------
- Strategy: no BUY order when recomputed daily budget ``tv <= 0``.
- Engine: ``target_value <= 0`` never sizes a BUY (no +90k 1-share path).
- Positive budget + share > budget but ≤ budget+90k still allows 1 share.

How to run
----------
    python -m pytest tests/test_zero_budget_buy.py -q
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
import pytest

from src.engine.backtester import Backtester
from src.logic.entry_gate import EntryGateConfig, GATE_NONE
from src.logic.strategy import (
    Order,
    Position,
    PositionStatus,
    SignalType,
    StrategyEngine,
)


class MemStorage:
    def __init__(self, frames: Dict[str, pd.DataFrame]):
        self._frames = frames

    def load_data(self, ticker: str) -> Optional[pd.DataFrame]:
        df = self._frames.get(ticker)
        return None if df is None else df.copy()


def _ohlcv(closes: List[float], start: str = "2024-01-02") -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(closes))
    open_ = [closes[0]] + closes[:-1]
    return pd.DataFrame(
        {
            "Open": open_,
            "High": [c * 1.01 for c in closes],
            "Low": [c * 0.99 for c in closes],
            "Close": closes,
            "Adj Close": closes,
            "Volume": [1_000_000] * len(closes),
        },
        index=idx,
    )


def _accum(ticker: str, avg: float = 40_000.0) -> Position:
    return Position(
        ticker,
        shares=10,
        avg_price=avg,
        total_invested=avg * 10,
        highest_3d_median=50_000.0,
        status=PositionStatus.ACCUMULATING,
    )


def test_strategy_skips_buy_when_cohort_top10_pushes_weak_name_to_zero() -> None:
    """
    Small ACCUM cohort (≤10) → A gets 300k; same-day high-FMS admits grow the
    cohort past 10 and push weak A outside top-10 + below median → tv=0.
    Must not emit a zero-budget BUY for A.
    """
    px = 50_000.0
    # 9 held ACCUM (all ≤10 → 300k) + 5 strong new admits → cohort of 14
    held = [f"H{i}" for i in range(1, 10)]
    news = [f"N{i}" for i in range(1, 6)]
    frames = {t: _ohlcv([px] * 60) for t in held + news}
    day = frames["H1"].index[-1]
    scores = {f"H{i}": float(50 - 5 * (i - 1)) for i in range(1, 10)}  # 50,45,..10
    scores.update({f"N{i}": float(100 - 5 * (i - 1)) for i in range(1, 6)})  # 100..80
    fms = pd.DataFrame({"FMS": scores})
    positions = {t: _accum(t) for t in held}
    engine = StrategyEngine(entry_gate=EntryGateConfig(gate_id=GATE_NONE))
    orders = engine.get_orders(day, positions, fms, frames, cash_balance=1e9)
    buys = [o for o in orders if o.signal_type == SignalType.BUY]
    by_ticker = {o.ticker: o for o in buys}
    assert "H9" not in by_ticker, "H9 must not BUY after falling outside cohort top-10"
    assert all((o.target_value or 0) > 0 for o in buys)


def test_execute_orders_skips_zero_target_buy() -> None:
    """Defense in depth: even a stray tv=0 BUY must not fill 1 share."""
    df = _ohlcv([50_000.0] * 10, start="2024-06-03")
    day = df.index[-1]
    storage = MemStorage({"CHEAP.KS": df})
    bt = Backtester(
        start_date=day,
        end_date=day,
        initial_capital=1e9,
        storage=storage,
        seed_symbols=[],
        write_snapshots=False,
    )
    bt.cash = 1e9
    bt.reset_daily_events()
    order = Order(
        "CHEAP.KS",
        SignalType.BUY,
        0,
        target_value=0.0,
        reason="ZERO_BUDGET_REGRESSION",
    )
    bt.execute_orders([order], day)
    assert "CHEAP.KS" not in bt.positions
    assert bt.daily_events["new_buys"] == []


def test_execute_orders_still_allows_one_share_within_budget_plus_90k() -> None:
    """Doc §3.B: share > budget but ≤ budget+90k → buy exactly 1 share."""
    closes = [250_000.0] * 10
    df = _ohlcv(closes, start="2024-06-03")
    day = df.index[-1]
    df.loc[day, "Open"] = 250_000.0
    storage = MemStorage({"PRICEY.KS": df})
    bt = Backtester(
        start_date=day,
        end_date=day,
        initial_capital=1e9,
        storage=storage,
        seed_symbols=[],
        write_snapshots=False,
    )
    bt.cash = 1e9
    bt.reset_daily_events()
    order = Order(
        "PRICEY.KS",
        SignalType.BUY,
        0,
        target_value=200_000.0,
        reason="CAP_ONE_SHARE",
    )
    bt.execute_orders([order], day)
    assert "PRICEY.KS" in bt.positions
    assert bt.positions["PRICEY.KS"].shares == 1
    assert bt.daily_events["new_buys"][0]["amount"] == pytest.approx(250_000.0)
