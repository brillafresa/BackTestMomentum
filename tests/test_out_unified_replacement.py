"""
Harness: v1.24.0 Exp_A production default — OUT unification / no 1.5 Rescue.

Purpose
-------
1. Default StrategyEngine / Backtester has ``unify_out_no_rescue=True`` (no Exp_B).
2. FMS=2.0 (hold band) does NOT Rescue LIQUIDATING; scheduled SELL continues.
3. LIQ Top-20 & FMS>=4.5 & Tradeable & open slot → ``readmit``: no SELL, BUY via potential_buys.
4. Same-day ``force_liquidity`` victims are excluded from same-day ``entry2`` readmit.
5. Duplicate-index FMS DataFrame handled safely by ``_finite_fms``.
6. Legacy opt-out ``unify_out_no_rescue=False`` preserves v1.20 Rescue for golden replay.

How to run
----------
    python -m pytest tests/test_out_unified_replacement.py -q
"""

from __future__ import annotations

from typing import List

import pandas as pd

from src.engine.backtester import Backtester
from src.logic.entry_gate import GATE_NONE, EntryGateConfig
from src.logic.strategy import (
    LIQ_REASON_FORCE_LIQUIDITY,
    LIQ_REASON_TREND_EXIT,
    Position,
    PositionStatus,
    SignalType,
    StrategyEngine,
    TRANSITION_READMIT,
)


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


def _liq(
    ticker: str,
    shares: int = 5,
    avg: float = 50.0,
    reason: str = LIQ_REASON_TREND_EXIT,
) -> Position:
    return Position(
        ticker,
        shares=shares,
        avg_price=avg,
        total_invested=avg * shares,
        highest_3d_median=avg,
        status=PositionStatus.LIQUIDATING,
        liquidation_start_shares=shares,
        liquidation_start_total_val=float(avg * shares),
        liquidation_reason=reason,
    )


def _engine(**kwargs) -> StrategyEngine:
    return StrategyEngine(
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
        **kwargs,
    )


def test_finite_fms_handles_duplicate_index():
    eng = _engine()
    fms = pd.DataFrame(
        {"FMS": [2.0, 3.0]},
        index=["DUP.KS", "DUP.KS"],
    )
    assert eng._finite_fms("DUP.KS", fms) == 2.0
    assert eng._get_target_value("DUP.KS", fms, set()) == 0.0  # 2.0 < 4.5


def test_default_unify_blocks_rescue_at_fms_2():
    """v1.24.0 default: FMS=2.0 does NOT Rescue trend_exit LIQUIDATING."""
    eng = _engine()
    assert eng.unify_out_no_rescue is True
    assert not hasattr(eng, "replace_weakest_at_cap")

    flat = _flat(60, 100.0)
    day = flat.index[-1]
    pos = _liq("HOLD.KS")
    orders = eng.get_orders(
        day,
        {"HOLD.KS": pos},
        pd.DataFrame({"FMS": [2.0]}, index=["HOLD.KS"]),
        {"HOLD.KS": flat},
        cash_balance=1e9,
    )
    assert pos.status == PositionStatus.LIQUIDATING
    assert any(o.signal_type == SignalType.SELL for o in orders)
    assert not any(o.signal_type == SignalType.BUY for o in orders)


def test_legacy_opt_out_still_rescues_at_fms_2():
    """Explicit unify_out_no_rescue=False preserves v1.20 Rescue for golden replay."""
    eng = _engine(unify_out_no_rescue=False)
    flat = _flat(60, 100.0)
    day = flat.index[-1]
    pos = _liq("HOLD.KS")
    orders = eng.get_orders(
        day,
        {"HOLD.KS": pos},
        pd.DataFrame({"FMS": [2.0]}, index=["HOLD.KS"]),
        {"HOLD.KS": flat},
        cash_balance=1e9,
    )
    assert pos.status == PositionStatus.ACCUMULATING
    assert not any(o.signal_type == SignalType.SELL for o in orders)
    assert not any(o.signal_type == SignalType.BUY for o in orders)


def test_liq_readmit_stops_sell_and_buys_same_day():
    """Top20 & FMS>=4.5 & Tradeable & open slot readmit: no SELL, BUY via potential_buys."""
    eng = _engine(max_positions=5)
    flat = _flat(60, 100.0)
    day = flat.index[-1]
    pos = _liq("STRONG.KS")
    fms = pd.DataFrame({"FMS": [5.0]}, index=["STRONG.KS"])
    orders = eng.get_orders(
        day, {"STRONG.KS": pos}, fms, {"STRONG.KS": flat}, cash_balance=1e9
    )
    assert pos.status == PositionStatus.ACCUMULATING
    assert pos.transition_tag == TRANSITION_READMIT
    assert pos.liquidation_reason == ""
    assert not any(o.signal_type == SignalType.SELL for o in orders)
    buys = [o for o in orders if o.signal_type == SignalType.BUY and o.ticker == "STRONG.KS"]
    assert buys and buys[0].target_value == 600_000.0


def test_force_liq_victim_not_readmitted_same_day_entry2():
    """
    A ticker forced into LIQUIDATING by cap/cash-short force_liquidity must NOT
    be re-admitted in same-day entry2 even if it still ranks Top20 & FMS>=4.5.
    """
    eng = _engine(max_positions=2, force_liq_on_cap=True)
    # WEAK has falling close (< EMA mid) so Group 1 selects it when at cap.
    falling = _ohlcv([100.0] * 55 + [95.0, 90.0, 85.0, 80.0, 75.0])
    flat = _flat(60, 100.0)
    day = flat.index[-1]
    positions = {
        "WEAK": _accum("WEAK", shares=100, avg=50.0),
        "KEEP": _accum("KEEP", shares=100, avg=50.0),
    }
    # WEAK still has FMS=5.0 (Top20 & >=4.5); no other unheld candidate exists so slot is free
    # after force_liq, yet entry2 must NOT readmit WEAK on the same day.
    fms = pd.DataFrame(
        {"FMS": [5.0, 8.0]},
        index=["WEAK", "KEEP"],
    )
    data = {"WEAK": falling, "KEEP": flat}
    eng.get_orders(day, positions, fms, data, cash_balance=1e9)
    assert positions["WEAK"].status == PositionStatus.LIQUIDATING
    assert positions["WEAK"].liquidation_reason == LIQ_REASON_FORCE_LIQUIDITY
    assert positions["KEEP"].status == PositionStatus.ACCUMULATING


def test_backtester_defaults_unify_true_and_no_exp_b(tmp_path):
    bt = Backtester(
        "2024-11-01",
        "2024-11-05",
        seed_symbols=[],
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs"),
        strategy_preset="legacy_v125",
    )
    assert bt.strategy.unify_out_no_rescue is True
    assert not hasattr(bt.strategy, "replace_weakest_at_cap")
    assert bt._fms_meta["unify_out_no_rescue"] is True
    assert "replace_weakest_at_cap" not in bt._fms_meta


def test_backtester_legacy_unify_false_opt_out(tmp_path):
    bt = Backtester(
        "2024-11-01",
        "2024-11-05",
        seed_symbols=[],
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs"),
        unify_out_no_rescue=False,
        strategy_preset="legacy_v125",
    )
    assert bt.strategy.unify_out_no_rescue is False
    assert bt._fms_meta["unify_out_no_rescue"] is False
