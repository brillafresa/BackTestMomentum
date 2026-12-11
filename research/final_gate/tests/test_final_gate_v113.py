"""Isolated unit tests for Final Gate forward-patched v1.13.16 strategy & adapter.

Purpose:
    Verify forward-ported defect fixes (#2 trailing full-exit slot release,
    #3 Backtester pending hard-stop hardening, #4 duplicate-index safety) and
    verbatim v1.13.16 strategy rules (#11 -999 overwrite, #12 Vol20<=0.45 cap,
    #13-#19 cohort budgets/EMA20+SMA20 exit/intraday hard-stop/max_positions=100/
    Top-50 EMA50 rescue) plus initial_snapshot parity across v113 and v125.

Run:
    python -m pytest research/final_gate/tests/ -q
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from research.final_gate.strategy_v113 import (
    StrategyEngineV113,
    V113Minus999FmsProvider,
    V113_ENTRY_GATE,
)
from src.engine.backtester import Backtester
from src.logic.entry_gate import GATE_NONE, GATE_VOL_CAP
from src.logic.strategy import (
    BuyLot,
    LIQ_REASON_TREND_EXIT,
    Order,
    Position,
    PositionStatus,
    SignalType,
)


def _ohlcv(
    dates: pd.DatetimeIndex,
    closes: List[float],
    lows: List[float] | None = None,
    opens: List[float] | None = None,
) -> pd.DataFrame:
    c = np.asarray(closes, dtype=float)
    o = np.asarray(opens if opens is not None else closes, dtype=float)
    lo = np.asarray(lows if lows is not None else closes, dtype=float)
    hi = np.maximum(np.maximum(o, c), lo)
    return pd.DataFrame(
        {"Open": o, "High": hi, "Low": lo, "Close": c, "Adj Close": c, "Volume": 100_000},
        index=dates,
    )


class _DummyProvider:
    formula_id = "alive_pullback_v5"

    def __init__(self, frame: pd.DataFrame, universe: List[str]) -> None:
        self._frame = frame
        self._universe = universe
        self.fallback_calls = 0

    def supports_entry_gate(self, gate_id: str) -> bool:
        return gate_id in (GATE_NONE, GATE_VOL_CAP)

    def universe(self, date: pd.Timestamp) -> List[str]:
        return list(self._universe)

    def fms_frame(self, date, data_map, **kwargs) -> pd.DataFrame:
        return self._frame.copy()


class _MemStorage:
    def __init__(self, frames: Dict[str, pd.DataFrame]) -> None:
        self._frames = frames

    def exists(self, ticker: str) -> bool:
        return ticker in self._frames

    def load_data(self, ticker: str) -> pd.DataFrame | None:
        df = self._frames.get(ticker)
        return df.copy() if df is not None else None


def test_hash11_minus999_adapter_overwrites_untradeable_and_resorts():
    """#11: ~Tradeable rows get FMS=-999.0, re-sort to bottom, and keep Vol20_Ann."""
    raw = pd.DataFrame(
        {
            "FMS": [12.0, 9.0, 6.0],
            "Tradeable": [False, True, True],
            "Vol20_Ann": [0.80, 0.30, 0.50],
        },
        index=["BAD.KS", "GOOD1.KS", "GOOD2.KS"],
    )
    prov = V113Minus999FmsProvider(_DummyProvider(raw, list(raw.index)))
    assert prov.supports_entry_gate(GATE_VOL_CAP)
    out = prov.fms_frame(pd.Timestamp("2025-01-10"), {})
    assert list(out.index) == ["GOOD1.KS", "GOOD2.KS", "BAD.KS"]
    assert float(out.loc["BAD.KS", "FMS"]) == -999.0
    assert float(out.loc["GOOD1.KS", "FMS"]) == 9.0
    assert float(out.loc["GOOD1.KS", "Vol20_Ann"]) == pytest.approx(0.30)


def test_hash2_trailing_full_exit_frees_slot_same_day():
    """#2: 1-share trailing full exit appends ticker to positions_to_close_intraday."""
    dates = pd.bdate_range("2025-01-02", periods=6)
    d_last = dates[-1]
    # avg=100, prior 3d median=120 (>=107 armed), HWM=120 -> trigger 111.6; day_low=110 triggers
    df_held = _ohlcv(
        dates,
        closes=[100.0, 120.0, 120.0, 120.0, 120.0, 115.0],
        lows=[100.0, 120.0, 120.0, 120.0, 120.0, 110.0],
        opens=[100.0, 120.0, 120.0, 120.0, 120.0, 115.0],
    )
    df_new = _ohlcv(dates, closes=[50_000.0] * 6)
    pos = {
        "ONE.KS": Position(
            ticker="ONE.KS",
            shares=1,
            avg_price=100.0,
            total_invested=100.0,
            highest_3d_median=120.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=dates[0], price=100.0, shares=1)],
        )
    }
    fms = pd.DataFrame(
        {"FMS": [10.0, 8.0], "Vol20_Ann": [0.20, 0.25], "Tradeable": [True, True]},
        index=["NEW.KS", "ONE.KS"],
    )
    # max_positions=1: ONLY if ONE.KS frees slot same day can NEW.KS enter!
    strat = StrategyEngineV113(max_positions=1)
    orders = strat.get_orders(
        d_last,
        pos,
        fms,
        {"ONE.KS": df_held, "NEW.KS": df_new},
        cash_balance=50_000_000.0,
    )
    sells = [o for o in orders if o.signal_type == SignalType.SELL and o.ticker == "ONE.KS"]
    buys = [o for o in orders if o.signal_type == SignalType.BUY and o.ticker == "NEW.KS"]
    assert len(sells) == 1 and sells[0].quantity == 1
    assert "TRAILING_STOP" in sells[0].reason
    assert len(buys) == 1, "Full 1-share trailing exit must free slot for same-day NEW.KS buy (#2)"


def test_hash3_backtester_blocks_buy_while_hard_stop_pending_and_keeps_stop():
    """#3: Backtester drops next-open BUY when HARD_STOP SELL is pending and keeps deferred stop."""
    dates = pd.bdate_range("2025-01-02", periods=5)
    bt = Backtester(
        start_date=dates[0],
        end_date=dates[-1],
        initial_capital=10_000_000.0,
        storage=_MemStorage({}),
        write_snapshots=False,
        write_state=False,
        strategy_preset="legacy_v125",
    )
    bt.positions["AAA.KS"] = Position(ticker="AAA.KS", shares=10, avg_price=1000.0)
    bt._enqueue_next_open(
        [
            Order("AAA.KS", SignalType.SELL, 10, reason="HARD_STOP_CLOSE"),
            Order("AAA.KS", SignalType.BUY, 0, target_value=300_000.0),
        ]
    )
    assert len(bt._pending_orders) == 1
    assert bt._pending_orders[0].signal_type == SignalType.SELL
    bt._reconcile_pending_with_positions()
    assert len(bt._pending_orders) == 1


def test_hash4_duplicate_index_fms_is_safe():
    """#4: Duplicate ticker rows in universe_fms do not crash StrategyEngineV113."""
    dates = pd.bdate_range("2025-01-02", periods=30)
    fms = pd.DataFrame(
        {"FMS": [9.0, 10.0], "Vol20_Ann": [0.25, 0.25], "Tradeable": [True, True]},
        index=["DUP.KS", "DUP.KS"],
    )
    strat = StrategyEngineV113()
    orders = strat.get_orders(
        dates[-1],
        {},
        fms,
        {"DUP.KS": _ohlcv(dates, [10_000.0] * 30)},
        cash_balance=50_000_000.0,
    )
    assert len([o for o in orders if o.ticker == "DUP.KS" and o.signal_type == SignalType.BUY]) == 1


def test_hash12_vol_cap_045_blocks_high_vol_new_entry():
    """#12: GATE_VOL_CAP (max_vol20=0.45) blocks >0.45 and admits <=0.45."""
    dates = pd.bdate_range("2025-01-02", periods=10)
    fms = pd.DataFrame(
        {"FMS": [12.0, 10.0], "Vol20_Ann": [0.46, 0.45], "Tradeable": [True, True]},
        index=["HIGHVOL.KS", "OKVOL.KS"],
    )
    strat = StrategyEngineV113()
    assert strat.entry_gate.gate_id == V113_ENTRY_GATE.gate_id == GATE_VOL_CAP
    assert strat.entry_gate.params["max_vol20"] == pytest.approx(0.45)
    orders = strat.get_orders(
        dates[-1],
        {},
        fms,
        {
            "HIGHVOL.KS": _ohlcv(dates, [10_000.0] * 10),
            "OKVOL.KS": _ohlcv(dates, [10_000.0] * 10),
        },
        cash_balance=50_000_000.0,
    )
    bought = [o.ticker for o in orders if o.signal_type == SignalType.BUY]
    assert bought == ["OKVOL.KS"]


def test_hash13_cohort_budget_300k_200k_0_and_minus999():
    """#13: Cohort Top-10 -> 300k, >= median -> 200k, below median -> 0, <=-999 -> 0."""
    # 15 tickers with scores 15..1 -> Top10 are T01..T10 (300k), median is 8.0,
    # Wait: make 21 tickers so median is rank 11 (200k) and rank 12..21 are <median (0).
    tickers = [f"T{i:02d}.KS" for i in range(1, 22)]
    scores = [float(22 - i) for i in range(1, 22)]  # T01=21 .. T11=11 (median) .. T21=1
    fms = pd.DataFrame({"FMS": scores}, index=tickers)
    strat = StrategyEngineV113()
    accum = set(tickers)
    assert strat._get_target_value("T01.KS", fms, accum) == 300_000.0
    assert strat._get_target_value("T10.KS", fms, accum) == 300_000.0
    assert strat._get_target_value("T11.KS", fms, accum) == 200_000.0
    assert strat._get_target_value("T12.KS", fms, accum) == 0.0

    # -999 always gets 0 even if sole member
    fms_bad = pd.DataFrame({"FMS": [-999.0]}, index=["BAD.KS"])
    assert strat._get_target_value("BAD.KS", fms_bad, {"BAD.KS"}) == 0.0


def test_hash14_trend_exit_ema20_sma20_ignores_fms_below_1_5():
    """#14: v1.13.16 uses Close<EMA20 & 5d<SMA20, NOT FMS<1.5."""
    dates = pd.bdate_range("2025-01-02", periods=30)
    # Rising closes -> stays ACCUM even with FMS=0.5 (<1.5)
    up_closes = [10_000.0 + i * 100.0 for i in range(30)]
    # Falling last 6 closes -> breaks EMA20 & 5d<SMA20 -> LIQUIDATING even with FMS=8.0
    down_closes = [20_000.0] * 24 + [18_000.0, 17_500.0, 17_000.0, 16_500.0, 16_000.0, 15_500.0]

    positions = {
        "UP.KS": Position("UP.KS", shares=10, avg_price=10_000.0, lots=[BuyLot(dates[0], 10_000.0, 10)]),
        "DOWN.KS": Position("DOWN.KS", shares=10, avg_price=16_000.0, lots=[BuyLot(dates[0], 16_000.0, 10)]),
    }
    fms = pd.DataFrame(
        {"FMS": [8.0, 0.5], "Vol20_Ann": [0.2, 0.2]},
        index=["DOWN.KS", "UP.KS"],
    )
    strat = StrategyEngineV113()
    strat.get_orders(
        dates[-1],
        positions,
        fms,
        {"UP.KS": _ohlcv(dates, up_closes), "DOWN.KS": _ohlcv(dates, down_closes)},
        cash_balance=50_000_000.0,
    )
    assert positions["UP.KS"].status == PositionStatus.ACCUMULATING
    assert positions["DOWN.KS"].status == PositionStatus.LIQUIDATING
    assert positions["DOWN.KS"].liquidation_reason == LIQ_REASON_TREND_EXIT


def test_hash16_intraday_low_hard_stop_fills_immediately():
    """#16: Intraday Low <= avg*0.88 triggers immediate HARD_STOP_m even if Close recovers."""
    dates = pd.bdate_range("2025-01-02", periods=5)
    df = _ohlcv(
        dates,
        closes=[10_000.0, 10_000.0, 10_000.0, 10_000.0, 9_800.0],
        lows=[10_000.0, 10_000.0, 10_000.0, 10_000.0, 8_700.0],
        opens=[10_000.0, 10_000.0, 10_000.0, 10_000.0, 9_500.0],
    )
    pos = {
        "HS.KS": Position("HS.KS", shares=5, avg_price=10_000.0, lots=[BuyLot(dates[0], 10_000.0, 5)])
    }
    strat = StrategyEngineV113()
    orders = strat.get_orders(
        dates[-1],
        pos,
        pd.DataFrame({"FMS": [5.0]}, index=["HS.KS"]),
        {"HS.KS": df},
        cash_balance=10_000_000.0,
    )
    hs = [o for o in orders if "HARD_STOP" in o.reason]
    assert len(hs) == 1
    assert hs[0].execution_price == pytest.approx(8_800.0)


def test_hash15_hash17_max_positions_100_and_top50_ema50_rescue():
    """#15 & #17: max_positions=100 (no force-liq at 30 held when cash ample) + Top-50 EMA50 rescue."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    rising = [10_000.0 + i * 50.0 for i in range(60)]
    positions: Dict[str, Position] = {}
    data_map: Dict[str, pd.DataFrame] = {}
    rows = []
    for i in range(30):
        t = f"H{i:02d}.KS"
        positions[t] = Position(t, shares=5, avg_price=10_000.0, lots=[BuyLot(dates[0], 10_000.0, 5)])
        data_map[t] = _ohlcv(dates, rising)
        rows.append((t, 5.0 + i * 0.1, 0.20))

    # Add 1 LIQUIDATING position inside Top-50 with Close >= EMA50 -> must rescue
    positions["RESC.KS"] = Position(
        "RESC.KS",
        shares=5,
        avg_price=10_000.0,
        status=PositionStatus.LIQUIDATING,
        newly_liquidating=False,
        liquidation_reason=LIQ_REASON_TREND_EXIT,
        lots=[BuyLot(dates[0], 10_000.0, 5)],
    )
    data_map["RESC.KS"] = _ohlcv(dates, rising)
    rows.append(("RESC.KS", 3.0, 0.20))

    fms = pd.DataFrame(
        {"FMS": [r[1] for r in rows], "Vol20_Ann": [r[2] for r in rows]},
        index=[r[0] for r in rows],
    ).sort_values("FMS", ascending=False)

    strat = StrategyEngineV113()
    assert strat.max_positions == 100
    strat.get_orders(dates[-1], positions, fms, data_map, cash_balance=100_000_000.0)

    # All 30 original positions stay ACCUM (no 25-slot cap force-liq)
    assert all(positions[f"H{i:02d}.KS"].status == PositionStatus.ACCUMULATING for i in range(30))
    # RESC.KS rescued back to ACCUM
    assert positions["RESC.KS"].status == PositionStatus.ACCUMULATING
    assert positions["RESC.KS"].liquidation_reason == ""


def test_initial_snapshot_loads_identically_on_v113_and_v125(tmp_path: Path):
    """Test 3 parity: initial_snapshot JSON loads identically for v113_patched and v125_prod."""
    dates = pd.bdate_range("2025-12-22", "2026-01-08")
    df_a = _ohlcv(dates, [10_000.0] * len(dates))
    storage = _MemStorage({"005930.KS": df_a})
    snap_path = tmp_path / "snap.json"
    snap_path.write_text(
        json.dumps(
            {
                "asof": "2026-01-01",
                "initial_cash_krw": 40_776.0,
                "initial_capital": 1_040_776.0,
                "holdings": [
                    {
                        "ticker": "005930.KS",
                        "ccy": "KRW",
                        "shares": 100,
                        "avg_price": 10_000.0,
                        "ref_px_20260101": 10_000.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    frame = pd.DataFrame(
        {"FMS": [8.0], "Tradeable": [True], "Vol20_Ann": [0.20]},
        index=["005930.KS"],
    )
    base = _DummyProvider(frame, ["005930.KS"])

    bt_v125 = Backtester(
        start_date=pd.Timestamp("2026-01-02"),
        end_date=pd.Timestamp("2026-01-08"),
        storage=storage,
        fms_provider=base,
        initial_snapshot_path=str(snap_path),
        seed_symbols=[],
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "v125"),
        strategy_preset="legacy_v125",
    )
    bt_v113 = Backtester(
        start_date=pd.Timestamp("2026-01-02"),
        end_date=pd.Timestamp("2026-01-08"),
        storage=storage,
        fms_provider=V113Minus999FmsProvider(base),
        entry_gate=V113_ENTRY_GATE,
        initial_snapshot_path=str(snap_path),
        seed_symbols=[],
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "v113"),
        strategy_preset="legacy_v125",
    )
    bt_v113.strategy = StrategyEngineV113()

    assert bt_v113.cash == bt_v125.cash == 40_776.0
    assert bt_v113.initial_capital == bt_v125.initial_capital == 1_040_776.0
    assert set(bt_v113.positions.keys()) == set(bt_v125.positions.keys()) == {"005930.KS"}

    bt_v125.run()
    bt_v113.run()
    assert len(bt_v125.history) > 0 and len(bt_v113.history) == len(bt_v125.history)
