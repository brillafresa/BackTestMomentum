"""
Harness: backtest validity — FX cash, T vs T+1 accounting, holidays,
slot replace, liquidity math, trailing rebuy, full-exit lifecycle (v1.16.0).

Purpose
-------
Prove engine accounting and position lifecycle without live data:
- FX KRW cash debits, holiday fill deferral, same-day slot replace.
- Hard-stop full exit deletes the position (no zero-share ACCUM ghost);
  rebuy is new-entry only.
- Trailing full exit (1-share) frees ACCUM slot same day via
  ``positions_to_close_intraday``.

How to run
----------
From repo root (no network / no DataFetcher)::

    python -m pytest tests/test_backtest_validity.py -q
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
import pytest

from src.engine.backtester import Backtester
from src.logic.currency import fx_rate_to_krw, has_bar_on
from src.logic.entry_gate import GATE_NONE, EntryGateConfig
from src.logic.strategy import (
    BuyLot,
    Order,
    Position,
    PositionStatus,
    SignalType,
    StrategyEngine,
)


class MemStorage:
    """Minimal StorageManager stand-in for engine tests."""

    def __init__(self, frames: Dict[str, pd.DataFrame]):
        self._frames = frames

    def load_data(self, ticker: str) -> Optional[pd.DataFrame]:
        df = self._frames.get(ticker)
        return None if df is None else df.copy()


def _ohlcv(
    closes: List[float],
    start: str = "2024-01-02",
    holiday_drop: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(closes))
    open_ = [closes[0]] + closes[:-1]
    df = pd.DataFrame(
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
    if holiday_drop is not None:
        drop = pd.Timestamp(holiday_drop).normalize()
        df = df[df.index.normalize() != drop]
    return df


def test_fx_rate_korea_is_one():
    assert fx_rate_to_krw("005930.KS", pd.Timestamp("2024-01-02")) == 1.0


def test_fx_rate_usd_uses_series():
    fx = pd.Series([1300.0, 1310.0], index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    assert fx_rate_to_krw("AAPL", pd.Timestamp("2024-01-03"), fx_usdkrw=fx) == 1310.0


def test_has_bar_on_false_when_holiday_gap():
    df = _ohlcv([100.0, 101.0, 102.0], holiday_drop=pd.Timestamp("2024-01-03"))
    assert has_bar_on(df, pd.Timestamp("2024-01-02"))
    assert not has_bar_on(df, pd.Timestamp("2024-01-03"))
    assert has_bar_on(df, pd.Timestamp("2024-01-04"))


def test_trailing_half_blocks_same_day_rebuy():
    closes = [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 112.0, 114.0, 116.0, 118.0]
    df = _ohlcv(closes)
    day = df.index[-1]
    df.loc[day, "Low"] = 90.0
    df.loc[day, "Open"] = 117.0
    df.loc[day, "Close"] = 95.0
    # FMS >= 1.5 so Priority-2 trend exit does not fire; trail path under test.
    pos = Position(
        ticker="MOCKA",
        shares=100,
        avg_price=50.0,
        total_invested=5000.0,
        highest_3d_median=120.0,
        status=PositionStatus.ACCUMULATING,
    )
    fms = pd.DataFrame({"FMS": [5.0]}, index=["MOCKA"])
    orders = StrategyEngine().get_orders(
        day,
        {"MOCKA": pos},
        fms,
        {"MOCKA": df},
        cash_balance=1e9,
    )
    trails = [o for o in orders if "TRAILING_STOP_HALF" in o.reason]
    buys = [o for o in orders if o.signal_type == SignalType.BUY and o.ticker == "MOCKA"]
    assert trails
    assert not buys, "Trailing half-stop must block same-ticker BUY same cycle"


def test_small_liquidation_increments_days_passed():
    # Price ~100 → 5 shares = 500 KRW value if FX=1; use KR ticker.
    # FMS < 1.5 so rescue gate cannot flip back to ACCUMULATING.
    from src.logic.strategy import LIQ_REASON_TREND_EXIT

    closes = [100.0] * 59 + [50.0]
    df = _ohlcv(closes)
    day = df.index[-1]
    pos = Position(
        ticker="005930.KS",
        shares=5,
        avg_price=40.0,  # hard-stop well below day_low so liquidation path runs
        total_invested=200.0,
        highest_3d_median=100.0,
        status=PositionStatus.LIQUIDATING,
        liquidation_start_shares=5,
        liquidation_start_total_val=500.0,
        liquidation_days_passed=0,
        newly_liquidating=False,
        liquidation_reason=LIQ_REASON_TREND_EXIT,
    )
    fms = pd.DataFrame({"FMS": [-1.0]}, index=["005930.KS"])

    StrategyEngine().get_orders(
        day,
        {"005930.KS": pos},
        fms,
        {"005930.KS": df},
        cash_balance=1e9,
    )
    assert pos.status == PositionStatus.LIQUIDATING
    assert pos.liquidation_days_passed == 1


def test_force_liquidate_reduces_buy_capital_needed():
    """When a potential buy is force-switched to LIQUIDATING, its TV leaves the need."""
    engine = StrategyEngine(max_positions=2)
    # Two weak accumulators eating slots; cash tiny so liquidity path runs
    n = 60
    base = _ohlcv([100.0 + i * 0.01 for i in range(n)])
    day = base.index[-1]
    # Make closes below midpoint so group1 can liquidate
    weak_a = base.copy()
    weak_b = base.copy()
    # Stay above hard-stop (avg×0.88=88) so N2 next-open HS does not preempt force_liq.
    weak_a.loc[day, "Close"] = 90.0
    weak_b.loc[day, "Close"] = 90.0
    strong = base.copy()
    strong.loc[day, "Close"] = 200.0

    positions = {
        "WEAKA": Position(
            "WEAKA",
            shares=10,
            avg_price=100.0,
            total_invested=1000.0,
            highest_3d_median=100.0,
            status=PositionStatus.ACCUMULATING,
        ),
        "WEAKB": Position(
            "WEAKB",
            shares=10,
            avg_price=100.0,
            total_invested=1000.0,
            highest_3d_median=100.0,
            status=PositionStatus.ACCUMULATING,
        ),
    }
    # FMS ranks: STRONG top, weaks low — and weaks still in potential_buys
    fms = pd.DataFrame(
        {"FMS": [10.0, -5.0, -6.0]},
        index=["STRONG", "WEAKA", "WEAKB"],
    )
    data_map = {"WEAKA": weak_a, "WEAKB": weak_b, "STRONG": strong}
    # Cash 0 → shortfall; force liquidate should free and allow STRONG entry
    orders = engine.get_orders(day, positions, fms, data_map, cash_balance=0.0)
    assert positions["WEAKA"].status == PositionStatus.LIQUIDATING or positions[
        "WEAKB"
    ].status == PositionStatus.LIQUIDATING
    buys = [o for o in orders if o.signal_type == SignalType.BUY and o.ticker == "STRONG"]
    assert buys, "Freed slot must allow same-day §3.B new-entry (STRONG)"


def test_hard_stop_proceeds_count_toward_liquidity():
    """Hard-stop KRW proceeds should reduce need to force-liquidate others."""
    engine = StrategyEngine(max_positions=100, hard_stop_mode="intraday_low")
    n = 60
    df_stop = _ohlcv([100.0] * n)
    day = df_stop.index[-1]
    df_stop.loc[day, "Low"] = 50.0
    df_stop.loc[day, "Open"] = 50.0
    df_stop.loc[day, "Close"] = 50.0

    df_keep = _ohlcv([100.0 + i * 0.1 for i in range(n)])  # uptrend-ish for EMA

    positions = {
        "STOPME": Position(
            "STOPME",
            shares=100,
            avg_price=200.0,  # hard stop at 186; low=50
            total_invested=20000.0,
            highest_3d_median=100.0,
            status=PositionStatus.ACCUMULATING,
        ),
        "KEEPME": Position(
            "KEEPME",
            shares=10,
            avg_price=100.0,
            total_invested=1000.0,
            highest_3d_median=100.0,
            status=PositionStatus.ACCUMULATING,
        ),
    }
    fms = pd.DataFrame({"FMS": [8.0, 8.0]}, index=["STOPME", "KEEPME"])
    # Cash barely below KEEPME daily TV if hard-stop proceeds ignored;
    # with proceeds (100*50=5000 KRW for KR names) cash is ample.
    # Use .KS so FX=1.
    positions = {
        "STOPME.KS": positions["STOPME"],
        "KEEPME.KS": positions["KEEPME"],
    }
    positions["STOPME.KS"].ticker = "STOPME.KS"
    positions["KEEPME.KS"].ticker = "KEEPME.KS"
    data_map = {"STOPME.KS": df_stop, "KEEPME.KS": df_keep}
    fms = pd.DataFrame({"FMS": [8.0, 8.0]}, index=["STOPME.KS", "KEEPME.KS"])
    # Scale hard-stop so proceeds cover KEEPME daily TV (FMS≥7.5 → high-tier 900k).
    # 20000 * 50 open = 1_000_000 KRW proceeds > 900k need.
    positions["STOPME.KS"].shares = 20000
    positions["STOPME.KS"].total_invested = 200.0 * 20000

    orders = engine.get_orders(
        day, positions, fms, data_map, cash_balance=0.0
    )
    assert positions["KEEPME.KS"].status == PositionStatus.ACCUMULATING
    # KEEPME should not be force-switched to liquidating solely for cash
    assert positions["KEEPME.KS"].status != PositionStatus.LIQUIDATING


def test_accounting_t_equity_excludes_t1_open_fills():
    """Day-T history must be recorded before T+1 open fills hit cash."""
    closes = [10.0, 10.0, 10.0, 10.0, 10.0]
    df = _ohlcv(closes, start="2024-06-03")
    # Only KR ticker so FX=1; price 10 → seed 10M buys many shares
    storage = MemStorage({"SEED.KS": df})
    start, end = df.index[0], df.index[-1]
    bt = Backtester(
        start_date=start,
        end_date=end,
        initial_capital=100_000_000.0,
        storage=storage,
        fx_usdkrw=None,
        fx_jpykrw=None,
        fx_hkdkrw=None,
        seed_symbols=["SEED.KS"],
        seed_value=10_000_000.0,
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(["SEED.KS"])
    bt.run()
    assert bt.history, "expected history rows"
    day0 = bt.history[0]
    # First decision day: seed is queued for next open, so cash still full
    assert day0["cash"] == pytest.approx(100_000_000.0)
    if len(bt.history) > 1:
        day1 = bt.history[1]
        assert day1["cash"] < 100_000_000.0


def test_holiday_defers_open_fill_but_allows_status_decision():
    """No bar on date ⇒ no fill; LIQUIDATING transition still allowed via as-of."""
    # Build calendar with a gap day that is still in B-day range
    closes = [100.0] * 10
    idx = pd.bdate_range("2024-06-03", periods=10)
    holiday = idx[5]
    df_full = _ohlcv(closes, start="2024-06-03")
    df = df_full[df_full.index != holiday].copy()
    assert holiday not in df.index

    storage = MemStorage({"AAA.KS": df})
    # Position accumulating; force close < ema by flattening late prices then drop
    # Use short EMA path: put close well below long average — with flat 100, EMA~100.
    # Manually set status transition by making last available close < ema:
    # after building, set last close to 50.
    last = df.index[-1]
    df.loc[df.index[-3]:, "Close"] = 50.0
    storage = MemStorage({"AAA.KS": df})

    pos = Position(
        "AAA.KS",
        shares=20,
        avg_price=100.0,
        total_invested=2000.0,
        highest_3d_median=100.0,
        status=PositionStatus.ACCUMULATING,
    )
    engine = StrategyEngine()
    # Decision on holiday using as-of data (slice <= holiday includes prior bar)
    slice_df = df[df.index <= holiday]
    fms = pd.DataFrame({"FMS": [-1.0]}, index=["AAA.KS"])
    orders = engine.get_orders(
        holiday,
        {"AAA.KS": pos},
        fms,
        {"AAA.KS": slice_df},
        cash_balance=1e9,
    )
    # Status may flip to LIQUIDATING (close 50 < EMA); no intraday stop fills
    intraday = [o for o in orders if o.execution_price is not None]
    assert not intraday
    # Next-day style sells may still be *decided*
    # Open fill must defer when engine runs
    pending = [o for o in orders if o.execution_price is None]
    bt = Backtester(
        start_date=idx[0],
        end_date=idx[-1],
        initial_capital=50_000_000.0,
        storage=storage,
        seed_symbols=[],
        strategy_preset="legacy_v125",
    )
    bt.positions = {"AAA.KS": pos}
    bt._pending_orders = [
        Order("AAA.KS", SignalType.SELL, 5, reason="TEST_DEFER")
    ]
    filled = bt._try_fill_pending(holiday)
    assert filled == 0
    assert len(bt._pending_orders) == 1
    # Next session after holiday
    next_sess = df[df.index > holiday].index[0]
    filled2 = bt._try_fill_pending(next_sess)
    assert filled2 == 1


def test_us_buy_debits_cash_in_krw():
    closes = [100.0, 100.0, 100.0, 100.0, 100.0]
    df = _ohlcv(closes, start="2024-06-03")
    fx = pd.Series(
        [1300.0] * len(df.index),
        index=df.index,
        name="USDKRW",
    )
    storage = MemStorage({"AAPL": df})
    bt = Backtester(
        start_date=df.index[0],
        end_date=df.index[-1],
        initial_capital=100_000_000.0,
        storage=storage,
        fx_usdkrw=fx,
        seed_symbols=["AAPL"],
        seed_value=1_300_000.0,  # → 10 shares at 100 USD * 1300,
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(["AAPL"])
    bt.run()
    assert len(bt.history) >= 2
    # After first open fill day, cash dropped by ~1.3M not ~1000
    day1_cash = bt.history[1]["cash"]
    assert day1_cash == pytest.approx(100_000_000.0 - 1_300_000.0, rel=0, abs=1.0)


def test_hard_stop_full_exit_deletes_position_no_ghost_accum():
    """Full hard-stop fill removes the ticker; rebuy is only via new-entry."""
    closes = [100.0] * 60
    df = _ohlcv(closes, start="2024-06-03")
    day = df.index[-1]
    df.loc[day, "Low"] = 50.0
    df.loc[day, "Open"] = 55.0
    storage = MemStorage({"DEAD.KS": df})
    bt = Backtester(
        start_date=day,
        end_date=day,
        initial_capital=1e9,
        storage=storage,
        seed_symbols=[],
        write_snapshots=False,
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
        strategy_preset="legacy_v125",
    )
    bt.positions["DEAD.KS"] = Position(
        "DEAD.KS",
        shares=10,
        avg_price=100.0,
        total_invested=1000.0,
        highest_3d_median=100.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(df.index[0], 100.0, 10)],
    )
    engine = StrategyEngine(
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
        hard_stop_mode="intraday_low",
    )
    fms = pd.DataFrame({"FMS": [5.0]}, index=["DEAD.KS"])
    orders = engine.get_orders(
        day, bt.positions, fms, {"DEAD.KS": df}, cash_balance=1e9
    )
    hard = [o for o in orders if "HARD_STOP" in o.reason]
    assert hard
    bt.reset_daily_events()
    bt.execute_orders(hard, day)
    assert "DEAD.KS" not in bt.positions

    # Next cycle: unheld — only new-entry path can BUY (needs Top20 + tv>0).
    # Alone with FMS 5.0 it is Top1; expect BUY via new-entry, not rescue.
    orders2 = engine.get_orders(
        day, bt.positions, fms, {"DEAD.KS": df}, cash_balance=1e9
    )
    buys = [o for o in orders2 if o.signal_type == SignalType.BUY and o.ticker == "DEAD.KS"]
    assert buys, "Deleted name may re-enter only as unheld new-entry"


def test_trailing_full_exit_frees_accum_slot_same_day():
    """1-share trail full exit must free ACCUM slot (positions_to_close_intraday)."""
    closes = [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 112.0, 114.0, 116.0, 118.0]
    df_one = _ohlcv(closes, start="2024-06-03")
    day = df_one.index[-1]
    df_one.loc[day, "Low"] = 90.0
    df_one.loc[day, "Open"] = 117.0
    df_new = _ohlcv([50.0] * len(closes), start="2024-06-03")
    engine = StrategyEngine(
        max_positions=1, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    positions = {
        "ONE": Position(
            "ONE",
            shares=1,
            avg_price=50.0,
            total_invested=50.0,
            highest_3d_median=120.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(df_one.index[0], 50.0, 1)],
        )
    }
    fms = pd.DataFrame({"FMS": {"NEW": 80.0, "ONE": 1.0}})
    orders = engine.get_orders(
        day,
        positions,
        fms,
        {"ONE": df_one, "NEW": df_new},
        cash_balance=1e9,
    )
    trails = [o for o in orders if "TRAILING_STOP_HALF" in o.reason]
    assert trails and trails[0].quantity == 1
    buys = [o for o in orders if o.signal_type == SignalType.BUY and o.ticker == "NEW"]
    assert buys, "Full trail exit must free slot for NEW same day"
