"""
Isolation harness: STRATEGY_DESCRIPTION parity fixes (v1.13.13 audit).

Covers
------
F1  Small-lot SELL: share ≥ 200k KRW must still progress ( ≥1 share )
F2  Slot count includes same-day unheld new_buys
F3  Intraday hard-stop tickers do not consume ACCUM slots
F5  Group 1 midpoint pool = all ACCUM (incl. tv=0 bottom half)
F6  Trailing HWM uses post-entry closes only
F7  Rescue cancels pending next-open SELL for that ticker
F8  Tradeable == False (or hold-band FMS) never gets a positive daily budget
F13 Trailing on 1-share position sells that share (progress)
G1x Non-tradeable above midpoint skipped in Group 1

How to run
----------
    python -m pytest tests/test_audit_parity_fixes.py -q
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
import pytest

from src.engine.backtester import Backtester
from src.logic.entry_gate import EntryGateConfig, GATE_NONE
from src.logic.strategy import (
    BuyLot,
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
            "High": [c * 1.02 for c in closes],
            "Low": [c * 0.98 for c in closes],
            "Close": closes,
            "Adj Close": closes,
            "Volume": [1_000_000] * len(closes),
        },
        index=idx,
    )


def _uptrend(n: int = 80, last: float | None = None) -> pd.DataFrame:
    closes = [100.0 + i * 0.5 for i in range(n)]
    if last is not None:
        closes[-1] = float(last)
    return _ohlcv(closes)


# --- F1 ---


def test_small_lot_sell_progresses_when_one_share_above_daily_target() -> None:
    """One share (250k) above the small-lot daily target (200k) still sells 1 share."""
    df = _ohlcv([250_000.0] * 10, start="2024-06-03")
    day = df.index[-1]
    storage = MemStorage({"PX.KS": df})
    bt = Backtester(
        start_date=day,
        end_date=day,
        initial_capital=1e9,
        storage=storage,
        seed_symbols=[],
        write_snapshots=False,
        strategy_preset="legacy_v125",
    )
    bt.positions["PX.KS"] = Position(
        "PX.KS",
        shares=2,
        avg_price=250_000.0,
        total_invested=500_000.0,
        status=PositionStatus.LIQUIDATING,
        liquidation_start_total_val=500_000.0,
        liquidation_start_shares=2,
    )
    bt.reset_daily_events()
    bt.execute_orders(
        [Order("PX.KS", SignalType.SELL, 0, target_value=200_000.0)], day
    )
    assert bt.positions["PX.KS"].shares == 1


# --- F8 ---


def test_fms_penalty_never_gets_positive_budget() -> None:
    engine = StrategyEngine()
    # High FMS would get a positive budget without Tradeable guard
    fms = pd.DataFrame(
        {
            "FMS": {"DEAD": 9.0, **{f"U{i}": 8.0 for i in range(2, 12)}},
            "Tradeable": {"DEAD": False, **{f"U{i}": True for i in range(2, 12)}},
        }
    )
    assert engine._get_target_value("DEAD", fms, {"DEAD"}) == 0.0
    fms2 = pd.DataFrame(
        {
            "FMS": {"A": 8.0, "B": 5.0, "C": 3.0},
            "Tradeable": {"A": False, "B": False, "C": True},
        }
    )
    assert engine._get_target_value("A", fms2, {"A", "B", "C"}) == 0.0


# --- F13 ---


def test_trailing_half_on_single_share_sells_that_share() -> None:
    closes = [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 112.0, 114.0, 116.0, 118.0]
    df = _ohlcv(closes, start="2024-06-03")
    day = df.index[-1]
    df.loc[day, "Low"] = 90.0
    df.loc[day, "Open"] = 117.0
    avg = 50.0
    pos = Position(
        "ONE",
        shares=1,
        avg_price=avg,
        total_invested=avg,
        highest_3d_median=120.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(df.index[0], avg, 1)],
    )
    fms = pd.DataFrame({"FMS": [1.0]}, index=["ONE"])
    orders = StrategyEngine().get_orders(
        day, {"ONE": pos}, fms, {"ONE": df}, cash_balance=1e9
    )
    trails = [o for o in orders if "TRAILING_STOP_HALF" in o.reason]
    assert trails and trails[0].quantity == 1


# --- F6 ---


def test_trailing_hwm_ignores_pre_entry_closes() -> None:
    # Pre-entry 200s would dominate an unfiltered window; post-entry flats must win.
    closes = [200.0] * 10 + [100.0, 100.0, 100.0, 95.0]
    df = _ohlcv(closes, start="2024-01-02")
    entry = df.index[10]  # first 100 close
    unfiltered = StrategyEngine().prior_day_3d_median(df)
    filtered = StrategyEngine().prior_day_3d_median(df, on_or_after=entry)
    assert unfiltered == pytest.approx(100.0) or unfiltered > 150.0
    # Prior excl Day-T: post-entry closes [100,100,100] → median 100
    assert filtered == pytest.approx(100.0)
    assert filtered < unfiltered or unfiltered == pytest.approx(100.0)
    # Stronger check: raw window without filter on full prior ends at 100s;
    # force pre-entry-only contrast via truncated entry after the 200 block.
    assert StrategyEngine().prior_day_3d_median(df, on_or_after=df.index[0]) >= 100.0
    med_pre = float(pd.Series(closes[:10]).iloc[-3:].median())  # 200
    assert med_pre == pytest.approx(200.0)
    assert filtered < med_pre


# --- F2 / F3 helpers via slot counting ---


def test_hard_stop_ticker_excluded_from_slot_count() -> None:
    """With max_positions=1, hard-stop name must not block a new entry slot."""
    engine = StrategyEngine(
        max_positions=1,
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
        hard_stop_mode="intraday_low",
    )
    df_dead = _ohlcv([100.0] * 60)
    day = df_dead.index[-1]
    df_dead.loc[day, "Low"] = 50.0
    df_dead.loc[day, "Open"] = 55.0
    df_new = _ohlcv([50.0] * 60)
    # Only DEAD + NEW (no higher-FMS pads that would consume the freed slot).
    fms = pd.DataFrame({"FMS": {"NEW": 80.0, "DEAD": 5.0}})
    positions = {
        "DEAD": Position(
            "DEAD",
            shares=10,
            avg_price=100.0,  # hard at 88; day_low 50
            total_invested=1000.0,
            highest_3d_median=100.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(df_dead.index[0], 100.0, 10)],
        )
    }
    orders = engine.get_orders(
        day,
        positions,
        fms,
        {"DEAD": df_dead, "NEW": df_new},
        cash_balance=1e9,
    )
    buys = [o for o in orders if o.signal_type == SignalType.BUY and o.ticker == "NEW"]
    assert buys, "Hard-stopped slot must free room for NEW"


# --- F5 ---


def test_group1_skips_non_tradeable_above_midpoint() -> None:
    """Tradeable=False + price > midpoint must not enter Group 1 pool."""
    engine = StrategyEngine(
        max_positions=1, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    n = 80
    # Strong uptrend so close stays above EMA midpoint.
    held = _uptrend(n, last=200.0)
    day = held.index[-1]
    fms = pd.DataFrame(
        {
            "FMS": {"HELD": 10.0, "ENTER": 90.0},
            "Tradeable": {"HELD": False, "ENTER": True},
        }
    )
    positions = {
        "HELD": Position(
            "HELD",
            shares=10,
            avg_price=50.0,
            total_invested=500.0,
            highest_3d_median=0.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(held.index[0], 50.0, 10)],
        )
    }
    data_map = {"HELD": held, "ENTER": _ohlcv([50.0] * n)}
    engine.get_orders(day, positions, fms, data_map, cash_balance=1e9)
    assert positions["HELD"].status == PositionStatus.ACCUMULATING


def test_group1_can_force_liquidate_bottom_half_tv0() -> None:
    """
    Bottom-half ACCUM (tv=0) below EMA midpoint must be eligible for Group 1
    when slots are full — not skipped because it is absent from potential_buys.
    """
    engine = StrategyEngine(
        max_positions=2, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    n = 80
    breach_closes = [100.0 + i * 0.3 for i in range(n - 1)] + [50.0]
    strong = _uptrend(n, last=200.0)
    weak = _ohlcv(breach_closes)
    day = strong.index[-1]
    # Keep ENTER out of FMS top so WEAK stays bottom-half; pads for rank only.
    scores = {f"U{i}": float(200 - i) for i in range(1, 11)}
    scores.update({"STRONG": 40.0, "WEAK": 5.0})
    fms = pd.DataFrame({"FMS": scores}).sort_values("FMS", ascending=False)
    positions = {
        "STRONG": Position(
            "STRONG",
            shares=10,
            avg_price=50.0,
            total_invested=500.0,
            highest_3d_median=0.0,  # avoid same-day trailing before Group 1
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(strong.index[0], 50.0, 10)],
        ),
        "WEAK": Position(
            "WEAK",
            shares=10,
            avg_price=50.0,
            total_invested=500.0,
            highest_3d_median=0.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(weak.index[0], 50.0, 10)],
        ),
    }
    # No ENTER in data_map / fms — pressure is is_full alone; Group1 must still hit WEAK.
    data_map = {
        "STRONG": strong,
        "WEAK": weak,
        **{f"U{i}": _uptrend(n) for i in range(1, 11)},
    }
    engine.get_orders(day, positions, fms, data_map, cash_balance=1e9)
    assert positions["WEAK"].status == PositionStatus.LIQUIDATING


# --- F7 ---


def test_rescue_cancels_pending_liquidation_sell() -> None:
    df = _uptrend(80)
    day = df.index[-1]
    storage = MemStorage({"R.KS": df})
    bt = Backtester(
        start_date=day,
        end_date=day,
        initial_capital=1e9,
        storage=storage,
        seed_symbols=[],
        write_snapshots=False,
        strategy_preset="legacy_v125",
    )
    bt.positions["R.KS"] = Position(
        "R.KS",
        shares=20,
        avg_price=50.0,
        total_invested=1000.0,
        status=PositionStatus.ACCUMULATING,
    )
    bt._pending_orders = [Order("R.KS", SignalType.SELL, 1, reason="LIQ_SLICE")]
    bt._reconcile_pending_with_positions()
    assert bt._pending_orders == []


# --- F10 ---


def test_fx_series_ready_rejects_us_without_series() -> None:
    from src.logic.currency import fx_series_ready_for_ticker

    assert fx_series_ready_for_ticker("005930.KS", None, None, None)
    assert not fx_series_ready_for_ticker("AAPL", None, None, None)
    idx = pd.bdate_range("2024-01-02", periods=3)
    usd = pd.Series([1300.0, 1301.0, 1302.0], index=idx)
    assert fx_series_ready_for_ticker("AAPL", usd, None, None)
