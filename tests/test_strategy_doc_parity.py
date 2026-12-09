"""
Harness: STRATEGY_DESCRIPTION.md §§3–5 trading-rule parity (doc is SSOT).

Purpose
-------
Lock liquidation slices, Rescue (Priority-2 trend-exit LIQUIDATING only:
FMS ≥ 1.5 → stop installment sells; then §3.B cuts — NOT Top20-gated;
Priority-3 force-liq never auto-rescues), trailing activation, and related
doc/code edges with Mock OHLCV/FMS only.

v1.20.0 baseline (v1.15.x restored): Rescue then §3.B sizes FMS 5.0 → 200k and
9.0 → 300k; the +90k one-share price cap follows the tier budget (mid tier:
280k bought / 300k skipped at FMS 5.0; high tier: 380k bought / 400k skipped
at FMS 8.0). Liquidation: small 200k/day, large 1/20 of start shares/day.

How to run
----------
From repo root (no network / no DataFetcher)::

    python -m pytest tests/test_strategy_doc_parity.py -q
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from src.engine.backtester import Backtester
from src.logic.strategy import (
    LIQ_REASON_FORCE_LIQUIDITY,
    LIQ_REASON_TREND_EXIT,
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


def _flat(n: int = 60, px: float = 100.0) -> pd.DataFrame:
    return _ohlcv([px] * n)


def _accum(ticker: str, shares: int = 10, avg: float = 50.0) -> Position:
    return Position(
        ticker,
        shares=shares,
        avg_price=avg,
        total_invested=avg * shares,
        highest_3d_median=avg,
        status=PositionStatus.ACCUMULATING,
    )


# --- §4 large lot / start-value freeze ---


def test_large_lot_sells_at_least_one_share_when_start_shares_lt_10():
    """Doc: 1/20 of start shares daily; must progress even if shares < 20."""
    engine = StrategyEngine()
    df = _flat(60, 200_000.0)  # 10 shares → 2M KRW large
    day = df.index[-1]
    pos = Position(
        "BIG.KS",
        shares=10,
        avg_price=200_000.0,
        total_invested=2_000_000.0,
        highest_3d_median=200_000.0,
        status=PositionStatus.LIQUIDATING,
        liquidation_start_shares=10,
        liquidation_start_total_val=2_000_000.0,
        liquidation_days_passed=0,
    )
    fms = pd.DataFrame({"FMS": [-1.0]}, index=["UNRELATED"])
    orders = engine.get_orders(day, {"BIG.KS": pos}, fms, {"BIG.KS": df}, cash_balance=1e9)
    sells = [o for o in orders if o.signal_type == SignalType.SELL and o.execution_price is None]
    assert sells, "Large lot must schedule a daily sell"
    assert sells[0].quantity >= 1
    assert pos.liquidation_days_passed == 1


def test_liquidation_size_mode_frozen_at_start_not_current_mark():
    """Once large at conversion, stay on 1/20-shares path even if mark falls ≤ 1M."""
    engine = StrategyEngine()
    # Mark now 80k * 10 = 800k (would look “small”), but start was 2M large
    df = _flat(60, 80_000.0)
    day = df.index[-1]
    pos = Position(
        "WASBIG.KS",
        shares=10,
        avg_price=50.0,  # avoid hard stop
        total_invested=500.0,
        highest_3d_median=80_000.0,
        status=PositionStatus.LIQUIDATING,
        liquidation_start_shares=100,
        liquidation_start_total_val=2_000_000.0,
        liquidation_days_passed=0,
    )
    fms = pd.DataFrame({"FMS": [-1.0]}, index=["UNRELATED"])
    orders = engine.get_orders(
        day, {"WASBIG.KS": pos}, fms, {"WASBIG.KS": df}, cash_balance=1e9
    )
    sells = [
        o
        for o in orders
        if o.signal_type == SignalType.SELL and o.execution_price is None
    ]
    assert sells, "Frozen-large path must schedule a next-open sell"
    assert sells[0].target_value is None
    assert sells[0].quantity == 5  # ceil(100/20)


def test_newly_force_liquidated_not_rescued_same_day():
    """Priority-3 force-liquidate must not be undone by same-day FMS≥1.5 rescue."""
    from src.logic.entry_gate import EntryGateConfig, GATE_NONE

    engine = StrategyEngine(
        max_positions=2, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    a = _flat(60, 100.0)
    b = _flat(60, 100.0)
    strong = _flat(60, 100.0)
    day = a.index[-1]
    positions = {"A": _accum("A", avg=50.0), "B": _accum("B", avg=50.0)}
    fms = pd.DataFrame({"FMS": [10.0, 8.0, 5.0]}, index=["STRONG", "A", "B"])
    data_map = {"A": a, "B": b, "STRONG": strong}
    engine.get_orders(day, positions, fms, data_map, cash_balance=0.0)
    forced = [
        t
        for t, p in positions.items()
        if p.status == PositionStatus.LIQUIDATING
    ]
    assert forced, "Expected a force-liquidate to free a slot"
    for t in forced:
        assert positions[t].status == PositionStatus.LIQUIDATING
        assert positions[t].newly_liquidating is True
        assert positions[t].liquidation_reason == LIQ_REASON_FORCE_LIQUIDITY


def test_priority3_force_liq_next_day_unified_out_vs_legacy():
    """v1.24.0: P3 force_liq is on unified OUT axis (hold-band stays LIQ; Top20+>=4.5 readmits next day+).
    Legacy unify_out_no_rescue=False never auto-rescues P3 force_liq.
    """
    from src.logic.entry_gate import EntryGateConfig, GATE_NONE

    flat = _flat(60, 100.0)
    day = flat.index[-1]

    def _p3() -> Position:
        return Position(
            "P3.KS",
            shares=5,
            avg_price=50.0,
            total_invested=250.0,
            highest_3d_median=50.0,
            status=PositionStatus.LIQUIDATING,
            liquidation_start_shares=5,
            liquidation_start_total_val=500.0,
            newly_liquidating=False,
            liquidation_reason=LIQ_REASON_FORCE_LIQUIDITY,
        )

    # Default v1.24.0: hold-band FMS=2.0 stays LIQUIDATING
    eng_v124 = StrategyEngine(
        max_positions=5, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    pos_hold = _p3()
    orders_hold = eng_v124.get_orders(
        day,
        {"P3.KS": pos_hold},
        pd.DataFrame({"FMS": [2.0]}, index=["P3.KS"]),
        {"P3.KS": flat},
        cash_balance=1e9,
    )
    assert pos_hold.status == PositionStatus.LIQUIDATING
    assert pos_hold.liquidation_reason == LIQ_REASON_FORCE_LIQUIDITY
    assert any(o.signal_type == SignalType.SELL for o in orders_hold)

    # Default v1.24.0: next day+ Top20 & FMS>=4.5 & open slot readmits
    pos_readmit = _p3()
    orders_readmit = eng_v124.get_orders(
        day,
        {"P3.KS": pos_readmit},
        pd.DataFrame({"FMS": [8.0]}, index=["P3.KS"]),
        {"P3.KS": flat},
        cash_balance=1e9,
    )
    assert pos_readmit.status == PositionStatus.ACCUMULATING
    assert pos_readmit.transition_tag == "readmit"
    assert any(o.signal_type == SignalType.BUY for o in orders_readmit)
    assert not any(o.signal_type == SignalType.SELL for o in orders_readmit)

    # Legacy opt-out: P3 force_liq never auto-rescued even at FMS=8.0
    eng_legacy = StrategyEngine(
        max_positions=5,
        unify_out_no_rescue=False,
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
    )
    pos_legacy = _p3()
    orders_legacy = eng_legacy.get_orders(
        day,
        {"P3.KS": pos_legacy},
        pd.DataFrame({"FMS": [8.0]}, index=["P3.KS"]),
        {"P3.KS": flat},
        cash_balance=1e9,
    )
    assert pos_legacy.status == PositionStatus.LIQUIDATING
    assert pos_legacy.liquidation_reason == LIQ_REASON_FORCE_LIQUIDITY
    assert any(o.signal_type == SignalType.SELL for o in orders_legacy)


def test_liquidating_below_exit_keeps_selling():
    """FMS < 1.5 stays LIQUIDATING (installment sells continue; 1.0 is below the cut)."""
    from src.logic.entry_gate import EntryGateConfig, GATE_NONE

    engine = StrategyEngine(
        max_positions=5, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    flat = _flat(60, 100.0)
    day = flat.index[-1]
    pos = Position(
        "WEAK.KS",
        shares=5,
        avg_price=50.0,
        total_invested=250.0,
        highest_3d_median=50.0,
        status=PositionStatus.LIQUIDATING,
        liquidation_start_shares=5,
        liquidation_start_total_val=500.0,
        liquidation_reason=LIQ_REASON_TREND_EXIT,
    )
    fms = pd.DataFrame({"FMS": [1.0]}, index=["WEAK.KS"])
    orders = engine.get_orders(
        day, {"WEAK.KS": pos}, fms, {"WEAK.KS": flat}, cash_balance=1e9
    )
    assert pos.status == PositionStatus.LIQUIDATING
    assert any(o.signal_type == SignalType.SELL for o in orders)


def test_liquidating_hold_band_continues_selling_under_v124():
    """v1.24.0: 1.5 <= FMS < 4.5 does NOT Rescue LIQUIDATING; scheduled SELL continues."""
    from src.logic.entry_gate import EntryGateConfig, GATE_NONE

    engine = StrategyEngine(
        max_positions=5, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    flat = _flat(60, 100.0)
    day = flat.index[-1]
    pos = Position(
        "HOLD.KS",
        shares=5,
        avg_price=50.0,
        total_invested=250.0,
        highest_3d_median=50.0,
        status=PositionStatus.LIQUIDATING,
        liquidation_start_shares=5,
        liquidation_start_total_val=500.0,
        liquidation_reason=LIQ_REASON_TREND_EXIT,
    )
    fms = pd.DataFrame({"FMS": [2.0]}, index=["HOLD.KS"])
    orders = engine.get_orders(
        day, {"HOLD.KS": pos}, fms, {"HOLD.KS": flat}, cash_balance=1e9
    )
    assert pos.status == PositionStatus.LIQUIDATING
    assert not any(o.signal_type == SignalType.BUY for o in orders)
    assert any(o.signal_type == SignalType.SELL for o in orders)


def test_readmit_gated_on_open_slot_under_v124():
    """v1.24.0: LIQUIDATING cannot readmit when ACCUM slots are full (no 1.5 Rescue)."""
    from src.logic.entry_gate import EntryGateConfig, GATE_NONE

    engine = StrategyEngine(
        max_positions=1,
        force_liq_on_cap=False,
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
    )
    flat = _flat(60, 100.0)
    day = flat.index[-1]
    positions = {
        "SLOT": _accum("SLOT", avg=50.0),
        "LIQ": Position(
            "LIQ",
            shares=5,
            avg_price=50.0,
            total_invested=250.0,
            highest_3d_median=50.0,
            status=PositionStatus.LIQUIDATING,
            liquidation_start_shares=5,
            liquidation_start_total_val=500.0,
            liquidation_reason=LIQ_REASON_TREND_EXIT,
        ),
    }
    fms = pd.DataFrame({"FMS": [8.0, 3.0]}, index=["LIQ", "SLOT"])
    data_map = {"SLOT": flat, "LIQ": flat.copy()}
    engine.get_orders(day, positions, fms, data_map, cash_balance=1e9)
    assert positions["LIQ"].status == PositionStatus.LIQUIDATING


def test_readmit_then_accum_budget_tiers():
    """v1.24.0: Top20 + FMS>=4.5 + open slot readmits LIQ and sizes buys (600k mid / 900k high)."""
    from src.logic.entry_gate import EntryGateConfig, GATE_NONE

    engine = StrategyEngine(
        max_positions=5, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    flat = _flat(60, 100.0)
    day = flat.index[-1]

    def _liq(ticker: str) -> Position:
        return Position(
            ticker,
            shares=5,
            avg_price=50.0,
            total_invested=250.0,
            highest_3d_median=50.0,
            status=PositionStatus.LIQUIDATING,
            liquidation_start_shares=5,
            liquidation_start_total_val=500.0,
            liquidation_reason=LIQ_REASON_TREND_EXIT,
        )

    pos5 = _liq("T5")
    orders5 = engine.get_orders(
        day, {"T5": pos5}, pd.DataFrame({"FMS": [5.0]}, index=["T5"]), {"T5": flat}, cash_balance=1e9
    )
    assert pos5.status == PositionStatus.ACCUMULATING
    buys5 = [o for o in orders5 if o.signal_type == SignalType.BUY and o.ticker == "T5"]
    assert buys5 and buys5[0].target_value == 600_000.0

    pos9 = _liq("T9")
    orders9 = engine.get_orders(
        day, {"T9": pos9}, pd.DataFrame({"FMS": [9.0]}, index=["T9"]), {"T9": flat.copy()}, cash_balance=1e9
    )
    assert pos9.status == PositionStatus.ACCUMULATING
    buys9 = [o for o in orders9 if o.signal_type == SignalType.BUY and o.ticker == "T9"]
    assert buys9 and buys9[0].target_value == 900_000.0


def test_readmit_blocked_when_not_tradeable():
    """v1.24.0: FMS>=4.5 + Tradeable=False blocks readmit (stays LIQUIDATING, keeps selling)."""
    from src.logic.entry_gate import EntryGateConfig, GATE_NONE

    engine = StrategyEngine(
        max_positions=5, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    flat = _flat(60, 100.0)
    day = flat.index[-1]
    pos = Position(
        "NT.KS",
        shares=5,
        avg_price=50.0,
        total_invested=250.0,
        highest_3d_median=50.0,
        status=PositionStatus.LIQUIDATING,
        liquidation_start_shares=5,
        liquidation_start_total_val=500.0,
        liquidation_reason=LIQ_REASON_TREND_EXIT,
    )
    fms = pd.DataFrame({"FMS": [8.0], "Tradeable": [False]}, index=["NT.KS"])
    orders = engine.get_orders(
        day, {"NT.KS": pos}, fms, {"NT.KS": flat}, cash_balance=1e9
    )
    assert pos.status == PositionStatus.LIQUIDATING
    assert not any(o.signal_type == SignalType.BUY for o in orders)
    assert any(o.signal_type == SignalType.SELL for o in orders)


# --- Trailing: prior-day 3d median activation ---


def test_trailing_activation_uses_prior_day_3d_median_not_stale_hwm_alone():
    """
    Doc: activation = prior-day 3d Close median >= avg*1.07.
    If HWM is high but prior 3d median has fallen below +7%, trailing must not arm.
    """
    # Rising then crash: prior 3d median (excl today) below avg*1.07,
    # while highest_3d_median on position is still elevated.
    closes = [100 + i for i in range(10)] + [50.0]  # today crashed
    df = _ohlcv(closes)
    # prior 3d = closes[-4:-1] = [107,108,109] median=108; avg=110 → 1.07*avg=117.7
    day = df.index[-1]
    prior_3d = float(df["Close"].iloc[-4:-1].median())
    avg = 110.0
    assert prior_3d < avg * 1.07
    # Keep day_low above hard stop (avg*0.88) so we only test trail activation.
    df.loc[day, "Low"] = 100.0
    df.loc[day, "Open"] = 105.0
    pos = Position(
        "T",
        shares=100,
        avg_price=avg,
        total_invested=avg * 100,
        highest_3d_median=200.0,  # stale high watermark
        status=PositionStatus.ACCUMULATING,
    )
    # day_low breaches HWM*0.93 but must NOT trail if inactive
    assert float(df.loc[day, "Low"]) <= 200.0 * 0.93
    fms = pd.DataFrame({"FMS": [1.0]}, index=["T"])
    orders = StrategyEngine().get_orders(day, {"T": pos}, fms, {"T": df}, cash_balance=1e9)
    trails = [o for o in orders if o.reason.startswith("TRAILING_STOP")]
    assert not trails


# --- Pending dedupe / holiday ---


def test_pending_next_open_orders_dedupe_per_ticker_signal():
    """Doc §5: no bar → keep order; must not stack duplicate next-open sells/buys."""
    df = _ohlcv([100.0] * 15, start="2024-06-03")
    holiday = df.index[5]
    df = df[df.index != holiday]
    storage = MemStorage({"AAA.KS": df})
    bt = Backtester(
        start_date=df.index[0],
        end_date=df.index[-1],
        initial_capital=1e8,
        storage=storage,
        seed_symbols=[],
    )
    o1 = Order("AAA.KS", SignalType.SELL, 5)
    o2 = Order("AAA.KS", SignalType.SELL, 5)
    bt._enqueue_next_open([o1])
    bt._enqueue_next_open([o2])
    assert len(bt._pending_orders) == 1


def test_no_liquidation_sell_scheduled_on_ticker_holiday():
    """Decision OK on holiday, but do not schedule/count a liquidation slice without a bar."""
    closes = [100.0] * 12
    idx = pd.bdate_range("2024-06-03", periods=12)
    holiday = idx[5]
    df_full = _ohlcv(closes, start="2024-06-03")
    df = df_full[df_full.index != holiday].copy()
    pos = Position(
        "AAA.KS",
        shares=50,
        avg_price=50.0,
        total_invested=2500.0,
        highest_3d_median=50.0,
        status=PositionStatus.LIQUIDATING,
        liquidation_start_shares=50,
        liquidation_start_total_val=500_000.0,
        liquidation_days_passed=0,
    )
    slice_df = df[df.index <= holiday]
    fms = pd.DataFrame({"FMS": [-1.0]}, index=["AAA.KS"])
    orders = StrategyEngine().get_orders(
        holiday, {"AAA.KS": pos}, fms, {"AAA.KS": slice_df}, cash_balance=1e9
    )
    sells = [o for o in orders if o.signal_type == SignalType.SELL]
    assert not sells
    assert pos.liquidation_days_passed == 0


# --- +90k cap vs liquidity need ---


def _buy_tickers_for_held(fms_value: float, price_krw: float) -> tuple:
    """Run one day with a held ACCUM KR name at ``price_krw``; return (buy tickers, status)."""
    engine = StrategyEngine(max_positions=100)
    df = _flat(60, price_krw)
    day = df.index[-1]
    positions = {"EXP.KS": _accum("EXP.KS", shares=1, avg=50.0)}
    fms = pd.DataFrame({"FMS": [fms_value, 8.0]}, index=["EXP.KS", "OTHER"])
    other = _flat(60, 100.0)
    orders = engine.get_orders(
        day,
        positions,
        fms,
        {"EXP.KS": df, "OTHER": other},
        cash_balance=1e9,  # plenty of cash — only the price cap decides
    )
    buys = [o for o in orders if o.signal_type == SignalType.BUY]
    return {o.ticker for o in buys}, positions["EXP.KS"].status


def test_price_above_budget_plus_90k_excluded_from_buy_capital_need():
    """Skip that day's buy (stay ACCUMULATING) — must not inflate cash-shortfall force path.

    Mid FMS tier (4.5 <= FMS < 7.5) budget is 200k → cap 290k (v1.20.0).
    """
    buys, status = _buy_tickers_for_held(5.0, 900_000.0)  # > 600k + 90k
    assert "EXP.KS" not in buys
    assert status == PositionStatus.ACCUMULATING


def test_price_within_mid_tier_cap_is_bought():
    """FMS 5.0 → 200k budget: a 280k share is within the +90k cap (290k)."""
    buys, status = _buy_tickers_for_held(5.0, 280_000.0)
    assert "EXP.KS" in buys
    assert status == PositionStatus.ACCUMULATING


def test_high_tier_price_cap_is_900k_plus_90k():
    """FMS 8.0 → 900k budget: 1.0M share exceeds the 990k cap; 980k is within it."""
    buys_over, status_over = _buy_tickers_for_held(8.0, 1_000_000.0)
    assert "EXP.KS" not in buys_over
    assert status_over == PositionStatus.ACCUMULATING
    buys_ok, _ = _buy_tickers_for_held(8.0, 980_000.0)
    assert "EXP.KS" in buys_ok
