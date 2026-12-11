"""
Harness: Step 4 opt-in StrategyEngine / Backtester knobs (v1.21+ / v1.22 N2).

- Explicit v1.20.0 kwargs keep golden history bit-identical.
- ``accum_high_krw`` / ``accum_mid_krw`` override instance budgets only.
- ``max_positions`` blocks new Top-20 admits; held ACCUM can still size.
- ``hard_stop_mode="daily_close"``: Close <= avg*0.88 → same-day fill at Close;
  Low piercing alone does not fire. Production default is ``daily_close_next_open``.

    python -m pytest tests/test_step4_engine_optins.py -q
"""

from __future__ import annotations

from typing import Dict, Set

import pandas as pd
import pytest

from src.data.storage import StorageManager
from src.engine.backtester import Backtester
from src.logic.entry_gate import GATE_NONE, EntryGateConfig
from src.logic.strategy import (
    BuyLot,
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
        {"Open": open_s, "High": close, "Low": low_s, "Close": close, "Volume": 1_000_000}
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


def test_legacy_v120_kwargs_match_golden(tmp_path):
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
    assert bt.strategy.ACCUM_BUDGET_HIGH_FMS_KRW == 300_000.0
    assert bt.strategy.ACCUM_BUDGET_MID_FMS_KRW == 200_000.0
    assert bt.strategy.max_positions == 100
    assert bt.strategy.hard_stop_mode == "intraday_low"
    assert bt._fms_meta.get("hard_stop_mode") == "intraday_low"


def test_budget_override_instance_only():
    fms = _fms({"A": 8.0, "B": 5.0})
    eng = StrategyEngine(accum_high_krw=1_200_000.0, accum_mid_krw=400_000.0)
    assert eng._get_target_value("A", fms, {"A", "B"}) == 1_200_000.0
    assert eng._get_target_value("B", fms, {"A", "B"}) == 400_000.0
    # Class constants stay N2 production for bare instances.
    assert StrategyEngine.ACCUM_BUDGET_HIGH_FMS_KRW == 900_000.0
    assert StrategyEngine()._get_target_value("A", fms, {"A"}) == 900_000.0


def test_max_positions_blocks_new_entry_not_held_accum():
    """cap=1: held ACCUM still gets buy; a second Top-20 name does not enter."""
    eng = StrategyEngine(
        max_positions=1, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    idx = pd.bdate_range("2024-01-02", periods=80)
    held_df = pd.DataFrame(
        {
            "Open": 100.0,
            "High": 101.0,
            "Low": 99.0,
            "Close": 100.0,
            "Volume": 1e6,
        },
        index=idx,
    )
    new_df = held_df.copy()
    day = idx[-1]
    held = Position(
        "HELD",
        shares=10,
        avg_price=100.0,
        total_invested=1000.0,
        highest_3d_median=100.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(idx[0], 100.0, 10)],
    )
    # High FMS peers so HELD and NEW are both Top-20 among ACCUM ∪ admits.
    scores = {f"P{i}": 9.0 - i * 0.01 for i in range(18)}
    scores["HELD"] = 10.0
    scores["NEW"] = 9.9
    fms = _fms(scores)
    data_map = {"HELD": held_df, "NEW": new_df}
    for t in scores:
        if t not in data_map:
            data_map[t] = held_df.copy()
    orders = eng.get_orders(
        day, {"HELD": held}, fms, data_map, cash_balance=1e9
    )
    buys = [o for o in orders if o.signal_type == SignalType.BUY]
    assert any(o.ticker == "HELD" for o in buys), "held ACCUM must still size"
    assert not any(o.ticker == "NEW" for o in buys), "new entry blocked at max_positions"


def test_daily_close_hard_stop_ignores_low_only_breach():
    eng = StrategyEngine(hard_stop_mode="daily_close")
    closes = [100.0] * 40
    lows = [100.0] * 39 + [50.0]  # Low pierces −12%
    opens = [100.0] * 39 + [95.0]
    closes[-1] = 95.0  # Close still above 88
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
    fms = _fms({"X": 5.0})
    orders = eng.get_orders(day, {"X": pos}, fms, {"X": df}, cash_balance=1e9)
    hard = [o for o in orders if "HARD_STOP" in o.reason]
    assert hard == []


def test_daily_close_hard_stop_fires_at_close():
    eng = StrategyEngine(hard_stop_mode="daily_close")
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
    fms = _fms({"X": 5.0})
    orders = eng.get_orders(day, {"X": pos}, fms, {"X": df}, cash_balance=1e9)
    hard = [o for o in orders if "HARD_STOP" in o.reason]
    assert len(hard) == 1
    assert hard[0].execution_price == pytest.approx(87.0)
    assert hard[0].quantity == 10


def test_production_default_is_daily_close_next_open():
    """N2 default: Low alone does not hard-stop; Close breach defers to next Open."""
    eng = StrategyEngine()
    assert eng.hard_stop_mode == "daily_close_next_open"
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
    fms = _fms({"X": 5.0})
    orders = eng.get_orders(day, {"X": pos}, fms, {"X": df}, cash_balance=1e9)
    assert [o for o in orders if "HARD_STOP" in o.reason] == []


def test_intraday_low_hard_stop_opt_in():
    eng = StrategyEngine(hard_stop_mode="intraday_low")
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
    fms = _fms({"X": 5.0})
    orders = eng.get_orders(day, {"X": pos}, fms, {"X": df}, cash_balance=1e9)
    hard = [o for o in orders if "HARD_STOP" in o.reason]
    assert hard and hard[0].execution_price == pytest.approx(88.0)  # stop price


def test_invalid_hard_stop_mode_raises():
    with pytest.raises(ValueError, match="hard_stop_mode"):
        StrategyEngine(hard_stop_mode="bogus")
