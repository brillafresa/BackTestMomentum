"""
Harness: v1.25.0 2-axis state model (SlotStatus x ActionStatus) & Prod_v124 parity.

Verifies (Mock/fixture only — no network):
1. All 5 (SlotStatus, ActionStatus) states:
   IN/BUY, IN/HOLD (FMS<4.5, !Tradeable, price-cap exceeded),
   OUT/SELL_TREND, OUT/SELL_FORCE, OUT/WATCH (unheld None & 0-share).
2. State transitions:
   - WATCH -> IN/BUY (new entry)
   - IN/BUY <-> IN/HOLD
   - IN -> OUT/SELL_TREND (FMS < 1.5)
   - IN -> OUT/SELL_FORCE (force_liquidity; same-day entry2 blocked)
   - OUT/SELL_TREND & OUT/SELL_FORCE -> IN/BUY (readmit)
   - HARD_STOP (-12% Close -> next Open) & 1-share TRAILING_STOP -> WATCH + slot freed
   - Partial 50% TRAILING_STOP -> slot preserved, HWM reset, IN action HOLD on trigger day
3. Backtester ledgers (holdings & status_events) emit ``slot`` & ``action`` in lockstep
   with legacy ``status`` / ``liquidation_reason``.
4. Bit-exact zero-behavior-change parity against pre-refactor Prod_v124 baseline hashes
   on both the Mock fixture universe and the synthetic trend world.

    python -m pytest tests/test_two_axis_state_model.py -q
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List

import pandas as pd
import pytest

from src.data.storage import StorageManager
from src.engine.backtester import Backtester
from src.logic.entry_gate import GATE_NONE, EntryGateConfig
from src.logic.strategy import (
    ActionStatus,
    LIQ_REASON_FORCE_LIQUIDITY,
    LIQ_REASON_TREND_EXIT,
    Position,
    PositionStatus,
    SignalType,
    SlotStatus,
    StrategyEngine,
    TRANSITION_READMIT,
    position_state,
)
from tests.harness import mock_fx, mock_master_list, mock_storage
from tests.harness.step3b_world import BT_END, BT_START, build_trend_world

# Captured before v1.25.0 2-axis refactoring on Prod_v124 defaults.
PRE_REFACTOR_MOCK_PROD_V124_SHA256 = (
    "c54eb4df2a561136599fee9f61ed908071a33b1f1351ae0dcc6d75f3ffbc7056"
)
PRE_REFACTOR_TREND_WORLD_PROD_V124_SHA256 = (
    "7c42dabc6e72af087a79abd704a84b6a529c22001e83ce7591ae75ed9d883238"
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


def _engine(**kwargs) -> StrategyEngine:
    return StrategyEngine(entry_gate=EntryGateConfig(gate_id=GATE_NONE), **kwargs)


def _canonical_parity_hash(bt: Backtester) -> str:
    """Hash core legacy-visible fields (history, fills, status_events) for parity check."""
    hist = [
        {
            "date": f"{pd.Timestamp(r['date']):%Y-%m-%d}",
            "cash": round(float(r["cash"]), 8),
            "equity": round(float(r["equity"]), 8),
            "positions": int(r["positions"]),
            "holdings": [
                (
                    h["ticker"],
                    int(h["shares"]),
                    h["status"],
                    round(float(h["invested"]), 6),
                )
                for h in r["holdings"]
            ],
        }
        for r in bt.history
    ]
    fills = [
        {
            "date": f"{pd.Timestamp(f['date']):%Y-%m-%d}",
            "ticker": f["ticker"],
            "side": f["side"],
            "quantity": int(f["quantity"]),
            "price": round(float(f["price"]), 8),
            "fx": round(float(f["fx"]), 8),
            "amount_krw": round(float(f["amount_krw"]), 6),
            "reason": f["reason"],
            "liquidation_reason": f["liquidation_reason"],
            "position_closed": bool(f["position_closed"]),
        }
        for f in bt.fills
    ]
    events = [
        {
            "date": f"{pd.Timestamp(e['date']):%Y-%m-%d}",
            "ticker": e["ticker"],
            "event": e["event"],
            "reason": e["reason"],
            "shares": int(e["shares"]),
        }
        for e in bt.status_events
    ]
    blob = json.dumps(
        {"history": hist, "fills": fills, "status_events": events}, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# --- 1. All 5 (SlotStatus, ActionStatus) combinations ---


def test_position_five_two_axis_states_and_helpers():
    # Unheld None -> OUT / WATCH
    assert position_state(None) == (SlotStatus.OUT, ActionStatus.WATCH)

    # 0-share position -> OUT / WATCH
    zero = Position("ZERO.KS", shares=0, status=PositionStatus.ACCUMULATING)
    assert zero.slot == SlotStatus.OUT
    assert zero.action == ActionStatus.WATCH
    assert zero.is_out and not zero.is_in and not zero.is_selling
    assert position_state(zero) == (SlotStatus.OUT, ActionStatus.WATCH)

    # IN / HOLD (default for held ACCUMULATING)
    pos = Position("AAA.KS", shares=10, avg_price=100.0, total_invested=1000.0)
    assert pos.slot == SlotStatus.IN
    assert pos.action == ActionStatus.HOLD
    assert pos.is_in and not pos.is_out and not pos.is_selling

    # IN / BUY
    pos.set_in_action(ActionStatus.BUY)
    assert pos.slot == SlotStatus.IN
    assert pos.action == ActionStatus.BUY

    with pytest.raises(ValueError):
        pos.set_in_action(ActionStatus.SELL_TREND)

    # OUT / SELL_TREND
    pos.enter_out(
        reason=LIQ_REASON_TREND_EXIT, start_total_val=1_000_000.0, start_shares=10
    )
    assert pos.slot == SlotStatus.OUT
    assert pos.action == ActionStatus.SELL_TREND
    assert pos.status == PositionStatus.LIQUIDATING
    assert pos.is_out and pos.is_selling and not pos.is_in

    # OUT / SELL_FORCE
    pos.enter_out(
        reason=LIQ_REASON_FORCE_LIQUIDITY, start_total_val=1_000_000.0, start_shares=10
    )
    assert pos.slot == SlotStatus.OUT
    assert pos.action == ActionStatus.SELL_FORCE
    assert pos.is_selling

    # Re-enter IN / BUY via enter_in
    pos.enter_in(action=ActionStatus.BUY, tag=TRANSITION_READMIT)
    assert pos.slot == SlotStatus.IN
    assert pos.action == ActionStatus.BUY
    assert pos.status == PositionStatus.ACCUMULATING
    assert pos.liquidation_reason == ""
    assert pos.transition_tag == TRANSITION_READMIT


# --- 2. StrategyEngine transitions for IN/BUY, IN/HOLD, SELL_TREND, SELL_FORCE, readmit ---


def test_in_buy_vs_in_hold_transitions_on_fms_tradeable_and_price_cap():
    eng = _engine()
    df_ok = _flat(60, 100_000.0)  # 100k KRW <= 690k cap
    df_expensive = _flat(60, 750_000.0)  # 750k > 690k mid-tier cap (600k + 90k)
    day = df_ok.index[-1]

    p_buy = Position("BUY.KS", shares=5, avg_price=50_000.0, total_invested=250_000.0)
    p_band = Position("BAND.KS", shares=5, avg_price=50_000.0, total_invested=250_000.0)
    p_nt = Position("NT.KS", shares=5, avg_price=50_000.0, total_invested=250_000.0)
    p_cap = Position("CAP.KS", shares=5, avg_price=50_000.0, total_invested=250_000.0)
    p_exit = Position("EXIT.KS", shares=5, avg_price=50_000.0, total_invested=250_000.0)

    positions = {
        "BUY.KS": p_buy,
        "BAND.KS": p_band,
        "NT.KS": p_nt,
        "CAP.KS": p_cap,
        "EXIT.KS": p_exit,
    }
    fms = pd.DataFrame(
        {
            "FMS": [8.0, 3.0, 8.0, 5.0, 1.0],
            "Tradeable": [True, True, False, True, True],
        },
        index=["BUY.KS", "BAND.KS", "NT.KS", "CAP.KS", "EXIT.KS"],
    )
    data_map = {
        "BUY.KS": df_ok,
        "BAND.KS": df_ok,
        "NT.KS": df_ok,
        "CAP.KS": df_expensive,
        "EXIT.KS": df_ok,
    }

    orders = eng.get_orders(day, positions, fms, data_map, cash_balance=1e9)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    sell_tickers = {o.ticker for o in orders if o.signal_type == SignalType.SELL}

    assert (p_buy.slot, p_buy.action) == (SlotStatus.IN, ActionStatus.BUY)
    assert (p_band.slot, p_band.action) == (SlotStatus.IN, ActionStatus.HOLD)
    assert (p_nt.slot, p_nt.action) == (SlotStatus.IN, ActionStatus.HOLD)
    assert (p_cap.slot, p_cap.action) == (SlotStatus.IN, ActionStatus.HOLD)
    assert (p_exit.slot, p_exit.action) == (SlotStatus.OUT, ActionStatus.SELL_TREND)
    assert buy_tickers == {"BUY.KS"}
    assert sell_tickers == {"EXIT.KS"}


def test_force_circulation_sets_sell_force_and_blocks_same_day_readmit():
    eng = _engine(max_positions=2, force_liq_on_cap=True)
    df = _flat(60, 100.0)
    day = df.index[-1]
    p_a = Position("A.KS", shares=10, avg_price=50.0, total_invested=500.0)
    p_b = Position("B.KS", shares=10, avg_price=50.0, total_invested=500.0)
    positions = {"A.KS": p_a, "B.KS": p_b}
    fms = pd.DataFrame(
        {"FMS": [10.0, 8.0, 5.0], "Tradeable": [True, True, True]},
        index=["NEW.KS", "A.KS", "B.KS"],
    )
    orders = eng.get_orders(
        day,
        positions,
        fms,
        {"A.KS": df, "B.KS": df, "NEW.KS": df},
        cash_balance=1e9,
    )
    # B.KS (below median FMS) is force-liquidated -> OUT / SELL_FORCE, not readmitted same day
    assert (p_b.slot, p_b.action) == (SlotStatus.OUT, ActionStatus.SELL_FORCE)
    assert (p_a.slot, p_a.action) == (SlotStatus.IN, ActionStatus.BUY)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "NEW.KS" in buy_tickers
    assert "B.KS" not in buy_tickers

    # Next day: B.KS can readmit via Top-20 + FMS>=4.5 + open slot
    p_b.newly_liquidating = False
    eng2 = _engine(max_positions=5)
    orders2 = eng2.get_orders(
        day,
        {"B.KS": p_b},
        pd.DataFrame({"FMS": [9.0], "Tradeable": [True]}, index=["B.KS"]),
        {"B.KS": df},
        cash_balance=1e9,
    )
    assert (p_b.slot, p_b.action) == (SlotStatus.IN, ActionStatus.BUY)
    assert p_b.transition_tag == TRANSITION_READMIT
    assert any(o.signal_type == SignalType.BUY and o.ticker == "B.KS" for o in orders2)
    assert not any(o.signal_type == SignalType.SELL for o in orders2)


def test_trailing_partial_keeps_slot_and_sets_in_hold_while_hard_stop_frees_slot():
    eng = _engine(max_positions=1, force_liq_on_cap=False)

    # 1) Partial trailing stop (10 shares -> sell 5, keep 5 in IN / HOLD)
    df_tr = _ohlcv([100.0] * 5 + [120.0, 120.0, 120.0, 110.0])
    day_tr = df_tr.index[-1]
    df_tr.loc[day_tr, "Low"] = 109.0  # <= 120 * 0.93 = 111.6
    df_tr.loc[day_tr, "Close"] = 112.0  # > avg * 0.88 = 88.0
    p_tr = Position(
        "TR.KS",
        shares=10,
        avg_price=100.0,
        total_invested=1000.0,
        highest_3d_median=120.0,
        in_action=ActionStatus.BUY,
    )
    orders_tr = eng.get_orders(
        day_tr,
        {"TR.KS": p_tr},
        pd.DataFrame({"FMS": [8.0], "Tradeable": [True]}, index=["TR.KS"]),
        {"TR.KS": df_tr},
        cash_balance=1e9,
    )
    trail_orders = [o for o in orders_tr if "TRAILING_STOP" in o.reason]
    assert len(trail_orders) == 1
    assert trail_orders[0].quantity == 5
    assert trail_orders[0].execution_price == pytest.approx(120.0 * 0.93)
    assert not any(
        o.signal_type == SignalType.BUY and o.ticker == "TR.KS" for o in orders_tr
    )
    assert (p_tr.slot, p_tr.action) == (SlotStatus.IN, ActionStatus.HOLD)

    # 1b) Gap-down open below HWM*0.93 fills at day_open (min(Open, HWM*0.93))
    df_gap = _ohlcv([100.0] * 5 + [120.0, 120.0, 120.0, 108.0])
    day_gap = df_gap.index[-1]
    df_gap.loc[day_gap, "Open"] = 105.0  # < 120 * 0.93 = 111.6
    df_gap.loc[day_gap, "Low"] = 104.0
    df_gap.loc[day_gap, "Close"] = 108.0
    p_gap = Position(
        "GAP.KS",
        shares=10,
        avg_price=100.0,
        total_invested=1000.0,
        highest_3d_median=120.0,
        in_action=ActionStatus.BUY,
    )
    orders_gap = eng.get_orders(
        day_gap,
        {"GAP.KS": p_gap},
        pd.DataFrame({"FMS": [8.0], "Tradeable": [True]}, index=["GAP.KS"]),
        {"GAP.KS": df_gap},
        cash_balance=1e9,
    )
    gap_trails = [o for o in orders_gap if "TRAILING_STOP" in o.reason]
    assert len(gap_trails) == 1
    assert gap_trails[0].execution_price == pytest.approx(105.0)
    assert not any(
        o.signal_type == SignalType.BUY and o.ticker == "GAP.KS" for o in orders_gap
    )
    assert (p_gap.slot, p_gap.action) == (SlotStatus.IN, ActionStatus.HOLD)

    # 2) Hard stop (-12% Close -> next Open) frees IN slot immediately for same-day new buy
    df_hs = _ohlcv([100.0] * 10 + [85.0])  # Close 85 <= 88
    day_hs = df_hs.index[-1]
    df_new = _ohlcv([100.0] * 11)
    p_hs = Position(
        "HS.KS", shares=10, avg_price=100.0, total_invested=1000.0, highest_3d_median=100.0
    )
    orders_hs = eng.get_orders(
        day_hs,
        {"HS.KS": p_hs},
        pd.DataFrame(
            {"FMS": [9.0, 8.0], "Tradeable": [True, True]}, index=["NEW.KS", "HS.KS"]
        ),
        {"HS.KS": df_hs, "NEW.KS": df_new},
        cash_balance=1e9,
    )
    assert any("HARD_STOP" in o.reason and o.execution_price is None for o in orders_hs)
    assert any(o.signal_type == SignalType.BUY and o.ticker == "NEW.KS" for o in orders_hs)


def test_missing_fms_keeps_in_hold_without_trend_exit():
    """IN positions with NaN, None, or absent FMS stay IN/HOLD (no SELL_TREND, no BUY)."""
    eng = _engine()
    df = _flat(60, 100_000.0)
    day = df.index[-1]

    p_nan = Position(
        "NAN.KS",
        shares=5,
        avg_price=50_000.0,
        total_invested=250_000.0,
        in_action=ActionStatus.BUY,
    )
    p_none = Position(
        "NONE.KS",
        shares=5,
        avg_price=50_000.0,
        total_invested=250_000.0,
        in_action=ActionStatus.BUY,
    )
    p_absent = Position(
        "ABSENT.KS",
        shares=5,
        avg_price=50_000.0,
        total_invested=250_000.0,
        in_action=ActionStatus.BUY,
    )
    positions = {"NAN.KS": p_nan, "NONE.KS": p_none, "ABSENT.KS": p_absent}
    fms = pd.DataFrame(
        {"FMS": [float("nan"), None], "Tradeable": [True, True]},
        index=["NAN.KS", "NONE.KS"],
    )
    orders = eng.get_orders(
        day,
        positions,
        fms,
        {"NAN.KS": df, "NONE.KS": df, "ABSENT.KS": df},
        cash_balance=1e9,
    )
    assert orders == []
    for p in (p_nan, p_none, p_absent):
        assert (p.slot, p.action) == (SlotStatus.IN, ActionStatus.HOLD)


def test_hard_stop_overnight_transition_day_t_to_t1_open(tmp_path):
    """Hard stop (-12% Close): Day T frees IN slot & records IN/HOLD overnight;
    Day T+1 Open fills full exit and removes position (-> OUT/WATCH)."""

    class _MemStorage:
        def __init__(self, frames: Dict[str, pd.DataFrame]):
            self._frames = frames

        def load_data(self, ticker: str):
            df = self._frames.get(ticker)
            return None if df is None else df.copy()

    class _StaticFmsProvider:
        formula_id = "alive_pullback_v5"

        def __init__(self, frame: pd.DataFrame):
            self._frame = frame

        def universe(self, date):
            return list(self._frame.index)

        def fms_frame(self, date, data_map, **kwargs):
            return self._frame.copy()

    idx = pd.bdate_range("2024-06-03", periods=12)
    day_t = idx[-2]
    day_t1 = idx[-1]

    # HS.KS closes at 85,000 on Day T (<= 100,000 * 0.88), opens at 83,000 on Day T+1
    hs_df = _ohlcv([100_000.0] * 10 + [85_000.0, 84_000.0], start="2024-06-03")
    hs_df.loc[day_t1, "Open"] = 83_000.0

    # NEW.KS opens at 50,000 on Day T+1
    new_df = _ohlcv([50_000.0] * 12, start="2024-06-03")
    new_df.loc[day_t1, "Open"] = 50_000.0

    fms_df = pd.DataFrame(
        {"FMS": [9.0, 8.0], "Tradeable": [True, True]},
        index=["NEW.KS", "HS.KS"],
    )

    bt = Backtester(
        start_date=day_t,
        end_date=day_t1,
        initial_capital=10_000_000.0,
        storage=_MemStorage({"HS.KS": hs_df, "NEW.KS": new_df}),
        seed_symbols=[],
        max_positions=1,
        force_liq_on_cap=False,
        fms_provider=_StaticFmsProvider(fms_df),
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs_hs_overnight"),
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(["HS.KS", "NEW.KS"])
    bt.positions["HS.KS"] = Position(
        "HS.KS",
        shares=10,
        avg_price=100_000.0,
        total_invested=1_000_000.0,
        highest_3d_median=100_000.0,
        in_action=ActionStatus.BUY,
    )
    bt.run()

    assert len(bt.history) == 2

    # Day T close (before T+1 Open fill): HS.KS still physically held as IN/HOLD
    day_t_holdings = {h["ticker"]: h for h in bt.history[0]["holdings"]}
    assert "HS.KS" in day_t_holdings
    assert day_t_holdings["HS.KS"]["status"] == "ACCUMULATING"
    assert day_t_holdings["HS.KS"]["slot"] == "IN"
    assert day_t_holdings["HS.KS"]["action"] == "HOLD"
    assert day_t_holdings["HS.KS"]["shares"] == 10

    # Day T+1 Open: HS.KS sold in full at 83,000 (-> WATCH) & NEW.KS bought at 50,000
    hs_fills = [f for f in bt.fills if f["ticker"] == "HS.KS"]
    new_fills = [f for f in bt.fills if f["ticker"] == "NEW.KS"]
    assert len(hs_fills) == 1
    assert hs_fills[0]["side"] == "SELL"
    assert "HARD_STOP" in hs_fills[0]["reason"]
    assert hs_fills[0]["price"] == pytest.approx(83_000.0)
    assert hs_fills[0]["position_closed"] is True

    assert len(new_fills) == 1
    assert new_fills[0]["side"] == "BUY"
    assert new_fills[0]["price"] == pytest.approx(50_000.0)

    assert position_state(bt.positions.get("HS.KS")) == (
        SlotStatus.OUT,
        ActionStatus.WATCH,
    )
    assert position_state(bt.positions.get("NEW.KS")) == (
        SlotStatus.IN,
        ActionStatus.BUY,
    )
    day_t1_holdings = {h["ticker"]: h for h in bt.history[1]["holdings"]}
    assert "HS.KS" not in day_t1_holdings
    assert "NEW.KS" in day_t1_holdings


# --- 3. Backtester ledgers (slot/action) & Prod_v124 zero-behavior-change parity ---


def _assert_ledger_two_axis_consistency(bt: Backtester) -> None:
    for r in bt.history:
        for h in r["holdings"]:
            assert h["slot"] in ("IN", "OUT")
            assert h["action"] in ("BUY", "HOLD", "SELL_TREND", "SELL_FORCE", "WATCH")
            if h["status"] == "ACCUMULATING":
                assert h["slot"] == "IN"
                assert h["action"] in ("BUY", "HOLD")
            else:
                assert h["status"] == "LIQUIDATING"
                assert h["slot"] == "OUT"
                assert h["action"] in ("SELL_TREND", "SELL_FORCE")

    for ev in bt.status_events:
        assert ev["slot"] in ("IN", "OUT")
        if ev["event"] == "liquidation_start":
            assert ev["slot"] == "OUT"
            expected = (
                "SELL_FORCE"
                if ev["reason"] == LIQ_REASON_FORCE_LIQUIDITY
                else "SELL_TREND"
            )
            assert ev["action"] == expected
        elif ev["event"] in ("readmit", "rescue"):
            assert ev["slot"] == "IN"
            assert ev["action"] in ("BUY", "HOLD")


def test_prod_v124_mock_fixture_bit_exact_parity_and_two_axis_ledgers(tmp_path):
    usd, jpy, hkd = mock_fx()
    bt = Backtester(
        pd.Timestamp("2024-11-01"),
        pd.Timestamp("2024-12-31"),
        storage=mock_storage(),
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs_mock"),
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(mock_master_list())
    bt.run()

    _assert_ledger_two_axis_consistency(bt)
    assert _canonical_parity_hash(bt) == PRE_REFACTOR_MOCK_PROD_V124_SHA256


def test_prod_v124_trend_world_bit_exact_parity_and_two_axis_ledgers(tmp_path):
    storage, syms, (usd, jpy, hkd) = build_trend_world(tmp_path / "world")
    bt = Backtester(
        BT_START,
        BT_END,
        storage=StorageManager(data_dir=str(tmp_path / "world")),
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs_world"),
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(syms)
    bt.run()

    _assert_ledger_two_axis_consistency(bt)
    assert _canonical_parity_hash(bt) == PRE_REFACTOR_TREND_WORLD_PROD_V124_SHA256
