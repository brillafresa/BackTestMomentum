"""
Harness: Step 5 trailing + intraday hard-stop guard (opt-in).

- Explicit v1.20.0 kwargs keep golden history bit-identical.
- ``intraday_hard_stop_guard_pct`` under ``daily_close_next_open``: Low breach →
  ``HARD_STOP_GUARD_m`` immediate; Close-only −12% still next-open.
- ``trailing_stop_mode=daily_close_next_open``: Close fire → deferred; reconcile
  keeps ``TRAILING_STOP`` while ACCUM; optional trail intraday guard.
- ``trail_activation_pct`` / ``trail_drop_pct`` override class mults.

    python -m pytest tests/test_step5_trailing_guard.py -q
"""

from __future__ import annotations

from typing import Dict

import pandas as pd
import pytest

from src.engine.backtester import Backtester
from src.logic.entry_gate import GATE_NONE, EntryGateConfig
from src.logic.strategy import (
    BuyLot,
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


def _accum_pos(ticker: str, df: pd.DataFrame, *, shares=10, avg=100.0, hwm=100.0) -> Position:
    return Position(
        ticker,
        shares=shares,
        avg_price=avg,
        total_invested=avg * shares,
        highest_3d_median=hwm,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(df.index[0], avg, shares)],
    )


def test_legacy_v120_parity_step5_knobs(tmp_path):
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
    s = bt.strategy
    assert s.intraday_hard_stop_guard_pct is None
    assert s.trailing_stop_mode == "intraday_low"
    assert s.trailing_intraday_guard_pct is None
    assert s.TRAIL_ACTIVATION_MULT == pytest.approx(1.07)
    assert s.TRAIL_TRIGGER_MULT == pytest.approx(0.93)
    assert bt._fms_meta.get("trailing_stop_mode") == "intraday_low"
    assert bt._fms_meta.get("intraday_hard_stop_guard_pct") is None


def test_hs_guard20_immediate_on_low_breach():
    eng = StrategyEngine(
        hard_stop_mode="daily_close_next_open",
        intraday_hard_stop_guard_pct=0.20,
    )
    # Close above −12% stop (88), Low at/below −20% (80) → guard immediate.
    closes = [100.0] * 39 + [95.0]
    lows = [100.0] * 39 + [80.0]
    opens = [100.0] * 39 + [90.0]
    df = _ohlcv(closes, low=lows, open_=opens)
    day = df.index[-1]
    orders = eng.get_orders(
        day, {"X": _accum_pos("X", df)}, _fms({"X": 8.0}), {"X": df}, cash_balance=1e9
    )
    hard = [o for o in orders if "HARD_STOP" in o.reason]
    assert len(hard) == 1
    assert hard[0].reason == "HARD_STOP_GUARD_m"
    assert hard[0].execution_price == pytest.approx(80.0)  # stop price (open > stop)
    assert hard[0].quantity == 10


def test_hs_guard20_gap_open_uses_open():
    eng = StrategyEngine(
        hard_stop_mode="daily_close_next_open",
        intraday_hard_stop_guard_pct=0.20,
    )
    closes = [100.0] * 39 + [78.0]
    lows = [100.0] * 39 + [75.0]
    opens = [100.0] * 39 + [76.0]  # gapped below stop 80
    df = _ohlcv(closes, low=lows, open_=opens)
    day = df.index[-1]
    orders = eng.get_orders(
        day, {"X": _accum_pos("X", df)}, _fms({"X": 5.0}), {"X": df}, cash_balance=1e9
    )
    hard = [o for o in orders if o.reason == "HARD_STOP_GUARD_m"]
    assert hard and hard[0].execution_price == pytest.approx(76.0)


def test_hs_guard_off_close_only_still_next_open():
    eng = StrategyEngine(
        hard_stop_mode="daily_close_next_open",
        intraday_hard_stop_guard_pct=0.20,
    )
    # Low above −20%, Close below −12% → deferred HARD_STOP_m (not guard).
    closes = [100.0] * 39 + [87.0]
    lows = [100.0] * 39 + [85.0]
    opens = [100.0] * 39 + [90.0]
    df = _ohlcv(closes, low=lows, open_=opens)
    day = df.index[-1]
    orders = eng.get_orders(
        day, {"X": _accum_pos("X", df)}, _fms({"X": 5.0}), {"X": df}, cash_balance=1e9
    )
    hard = [o for o in orders if "HARD_STOP" in o.reason]
    assert len(hard) == 1
    assert hard[0].reason == "HARD_STOP_m"
    assert hard[0].execution_price is None


def test_trail_width_overrides():
    eng = StrategyEngine(trail_activation_pct=0.10, trail_drop_pct=0.12)
    assert eng.TRAIL_ACTIVATION_MULT == pytest.approx(1.10)
    assert eng.TRAIL_TRIGGER_MULT == pytest.approx(0.88)
    assert StrategyEngine.TRAIL_ACTIVATION_MULT == 1.07
    assert StrategyEngine.TRAIL_TRIGGER_MULT == 0.93


def test_trailing_next_open_deferred_on_close():
    """Close breaches −7% of HWM; Low stays above → deferred TRAILING."""
    eng = StrategyEngine(
        hard_stop_mode="daily_close_next_open",
        trailing_stop_mode="daily_close_next_open",
        intraday_hard_stop_guard_pct=0.20,
    )
    # Build post-entry history so prior MED3 arms trail (+7% vs avg 100 → need >=107).
    # HWM=120 → trigger 120*0.93=111.6; Close=110 breaches; Low=112 does not.
    n = 40
    closes = [100.0] * (n - 5) + [108.0, 110.0, 112.0, 115.0, 110.0]
    lows = [100.0] * (n - 5) + [108.0, 110.0, 112.0, 115.0, 112.0]
    opens = list(closes)
    df = _ohlcv(closes, low=lows, open_=opens)
    day = df.index[-1]
    pos = _accum_pos("X", df, shares=10, avg=100.0, hwm=120.0)
    # Enough prior closes after entry for MED3 >= 107.
    orders = eng.get_orders(day, {"X": pos}, _fms({"X": 8.0}), {"X": df}, cash_balance=1e9)
    trails = [o for o in orders if "TRAILING_STOP" in o.reason]
    assert len(trails) == 1
    assert trails[0].execution_price is None
    assert trails[0].quantity == 5


def test_trailing_next_open_guard10_immediate():
    eng = StrategyEngine(
        hard_stop_mode="daily_close_next_open",
        trailing_stop_mode="daily_close_next_open",
        trailing_intraday_guard_pct=0.10,
        intraday_hard_stop_guard_pct=0.20,
    )
    n = 40
    # HWM=120 → trail fire 111.6; guard 108. Close stays above fire; Low hits guard.
    closes = [100.0] * (n - 5) + [108.0, 110.0, 112.0, 115.0, 114.0]
    lows = [100.0] * (n - 5) + [108.0, 110.0, 112.0, 115.0, 107.0]
    opens = [100.0] * (n - 5) + [108.0, 110.0, 112.0, 115.0, 113.0]
    df = _ohlcv(closes, low=lows, open_=opens)
    day = df.index[-1]
    pos = _accum_pos("X", df, shares=10, avg=100.0, hwm=120.0)
    orders = eng.get_orders(day, {"X": pos}, _fms({"X": 8.0}), {"X": df}, cash_balance=1e9)
    trails = [o for o in orders if "TRAILING_STOP" in o.reason]
    assert len(trails) == 1
    assert trails[0].execution_price is not None
    # open 113 > guard stop 108 → fill at 108
    assert trails[0].execution_price == pytest.approx(108.0)


class _MemStorage:
    def __init__(self, frames: Dict[str, pd.DataFrame]):
        self.frames = frames

    def load_data(self, t):
        return self.frames.get(t)

    def exists(self, t):
        return t in self.frames


def test_trailing_next_open_survives_reconcile_and_fills():
    """Deferred TRAILING while ACCUM must not be cancelled; fills next Open."""
    idx = pd.bdate_range("2024-01-02", periods=50)
    # Build arming MED3 then Close breach on day T; fill Open on T+1.
    closes = [100.0] * 45 + [108.0, 110.0, 112.0, 110.0, 109.0]
    # Day T (idx[-2]): Close=110, Low=112 (no intraday trail); T+1 Open=105
    opens = [100.0] * 45 + [108.0, 110.0, 112.0, 111.0, 105.0]
    lows = [100.0] * 45 + [108.0, 110.0, 112.0, 112.0, 104.0]
    df = pd.DataFrame(
        {
            "Open": opens,
            "High": [c * 1.01 for c in closes],
            "Low": lows,
            "Close": closes,
            "Volume": [1e6] * 50,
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
        trailing_stop_mode="daily_close_next_open",
        intraday_hard_stop_guard_pct=0.20,
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
        log_dir="logs_unused",
        strategy_preset="legacy_v125",
    )
    bt.positions["X"] = _accum_pos("X", df, shares=10, avg=100.0, hwm=120.0)
    fx = pd.Series(1300.0, index=idx)
    bt._fx_usdkrw, bt._fx_jpykrw, bt._fx_hkdkrw = fx, fx, fx
    data_map = {"X": df[df.index <= day_t]}
    orders = bt.strategy.get_orders(
        day_t, bt.positions, _fms({"X": 5.0}), data_map, cash_balance=1e9
    )
    trails = [o for o in orders if "TRAILING_STOP" in o.reason]
    assert trails and trails[0].execution_price is None
    bt._enqueue_next_open(trails)
    bt._reconcile_pending_with_positions()
    assert len(bt._pending_orders) == 1
    assert "TRAILING_STOP" in bt._pending_orders[0].reason
    n = bt._try_fill_pending(day_t1)
    assert n == 1
    assert bt.positions["X"].shares == 5
    sells = [f for f in bt.fills if f["side"] == "SELL"]
    assert len(sells) == 1
    assert sells[0]["price"] == pytest.approx(105.0)


def test_reconcile_keeps_trailing_like_hard_stop():
    bt = Backtester(
        pd.Timestamp("2024-06-03"),
        pd.Timestamp("2024-06-04"),
        seed_symbols=[],
        write_snapshots=False,
        write_state=False,
        log_dir="logs_unused",
        strategy_preset="legacy_v125",
    )
    bt.positions["X"] = Position(
        "X",
        shares=10,
        avg_price=100.0,
        total_invested=1000.0,
        highest_3d_median=120.0,
        status=PositionStatus.ACCUMULATING,
        lots=[BuyLot(pd.Timestamp("2024-01-02"), 100.0, 10)],
    )
    bt._pending_orders = [
        Order("X", SignalType.SELL, 5, reason="TRAILING_STOP_HALF_m", execution_price=None)
    ]
    bt._reconcile_pending_with_positions()
    assert len(bt._pending_orders) == 1
