"""
Harness: new-entry Top20 + Tradeable gate + absolute FMS buy budget.

Purpose
-------
Lock ``StrategyEngine._append_new_entries`` (unheld admits only):

- Candidate must rank ≤20 by pure FMS among (ACCUM ∪ same-day admits ∪ cand)
- ``Tradeable == False`` blocks admits even with top FMS
- Unheld admits require tv>0 → FMS >= 4.5 (absolute cut) after Tradeable
- LIQUIDATING resume is separate: FMS ≥ 1.5 stop-sells (see doc-parity harness)

How to run
----------
From repo root (no network / no DataFetcher)::

    python -m pytest tests/test_new_entry_top20.py -q
"""

from __future__ import annotations

from typing import Dict

import pandas as pd

from src.logic.entry_gate import EntryGateConfig, GATE_NONE
from src.logic.strategy import (
    LIQ_REASON_TREND_EXIT,
    Position,
    PositionStatus,
    SignalType,
    StrategyEngine,
)


def _ohlcv(n: int = 60, close: float = 50.0) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-02", periods=n)
    return pd.DataFrame(
        {
            "Open": [close] * n,
            "High": [close * 1.01] * n,
            "Low": [close * 0.99] * n,
            "Close": [close] * n,
            "Adj Close": [close] * n,
            "Volume": [1_000_000] * n,
        },
        index=idx,
    )


def _fms(scores: Dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({"FMS": scores}).sort_values("FMS", ascending=False)


def _accum(ticker: str) -> Position:
    return Position(
        ticker,
        shares=10,
        avg_price=40.0,
        total_invested=400.0,
        highest_3d_median=40.0,
        status=PositionStatus.ACCUMULATING,
    )


def _ranked_scores() -> Dict[str, float]:
    """
    T01..T10: FMS >= 7.5 → positive (high-tier) buys
    T11..T20: 1.5 <= FMS < 4.5 → admit-rank OK but tv=0 (no unheld BUY)
    T21..T30: lower FMS → outside combined top-20 once book fills
    """
    scores: Dict[str, float] = {}
    for i in range(1, 11):
        scores[f"T{i:02d}"] = 10.0 - 0.1 * (i - 1)  # 10.0 .. 9.1
    for i in range(11, 21):
        scores[f"T{i:02d}"] = 3.5 - 0.05 * (i - 11)  # 3.5 .. 3.05
    for i in range(21, 31):
        scores[f"T{i:02d}"] = 2.0 - 0.01 * (i - 21)
    return scores


def test_empty_book_admits_at_most_20_by_combined_rank():
    scores = _ranked_scores()
    fms = _fms(scores)
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    engine = StrategyEngine(
        max_positions=100, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    orders = engine.get_orders(day, {}, fms, data_map, cash_balance=1e12)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "T01" in buy_tickers
    assert "T10" in buy_tickers
    assert "T11" not in buy_tickers  # hold-band FMS → tv=0
    assert "T20" not in buy_tickers
    assert "T21" not in buy_tickers
    assert "T30" not in buy_tickers
    assert buy_tickers <= {f"T{i:02d}" for i in range(1, 21)}


def test_combined_rank_blocks_weak_candidates_when_book_already_strong():
    scores = _ranked_scores()
    fms = _fms(scores)
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    positions = {f"T{i:02d}": _accum(f"T{i:02d}") for i in range(1, 6)}
    engine = StrategyEngine(
        max_positions=100, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    orders = engine.get_orders(day, positions, fms, data_map, cash_balance=1e12)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "T06" in buy_tickers
    assert "T10" in buy_tickers
    assert "T20" not in buy_tickers  # hold-band
    assert "T21" not in buy_tickers
    assert "T25" not in buy_tickers


def test_weak_candidate_rejected_when_twenty_stronger_accumulating():
    scores = {f"H{i:02d}": float(20 - i) + 8.0 for i in range(1, 21)}  # H01..H20 high
    scores["WEAK"] = 1.0
    fms = _fms(scores)
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    positions = {f"H{i:02d}": _accum(f"H{i:02d}") for i in range(1, 21)}
    engine = StrategyEngine(
        max_positions=100, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    orders = engine.get_orders(day, positions, fms, data_map, cash_balance=1e12)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "WEAK" not in buy_tickers


def test_strong_candidate_enters_even_with_fullish_strong_book():
    scores = {f"H{i:02d}": 5.0 + 0.01 * i for i in range(1, 16)}  # 15 held mid band
    scores["STAR"] = 10.0
    fms = _fms(scores)
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    positions = {f"H{i:02d}": _accum(f"H{i:02d}") for i in range(1, 16)}
    engine = StrategyEngine(
        max_positions=100, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    orders = engine.get_orders(day, positions, fms, data_map, cash_balance=1e12)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "STAR" in buy_tickers


def test_liquidating_hold_band_not_rescued_but_top20_ge45_readmits():
    """v1.24.0: hold-band FMS=3.0 stays LIQUIDATING; Top20 & FMS>=4.5 readmits."""
    scores = {"LIQ_HOLD": 3.0, "LIQ_STRONG": 5.0, "WEAK": 1.0}
    fms = _fms(scores)
    data_map = {t: _ohlcv(close=50.0) for t in scores}
    day = next(iter(data_map.values())).index[-1]
    positions = {
        "LIQ_HOLD": Position(
            "LIQ_HOLD",
            shares=10,
            avg_price=40.0,
            total_invested=400.0,
            highest_3d_median=40.0,
            status=PositionStatus.LIQUIDATING,
            liquidation_start_shares=10,
            liquidation_start_total_val=500_000.0,
            liquidation_reason=LIQ_REASON_TREND_EXIT,
        ),
        "LIQ_STRONG": Position(
            "LIQ_STRONG",
            shares=10,
            avg_price=40.0,
            total_invested=400.0,
            highest_3d_median=40.0,
            status=PositionStatus.LIQUIDATING,
            liquidation_start_shares=10,
            liquidation_start_total_val=500_000.0,
            liquidation_reason=LIQ_REASON_TREND_EXIT,
        ),
    }
    engine = StrategyEngine(
        max_positions=100, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    orders = engine.get_orders(day, positions, fms, data_map, cash_balance=1e12)
    assert positions["LIQ_HOLD"].status == PositionStatus.LIQUIDATING
    assert any(o.signal_type == SignalType.SELL and o.ticker == "LIQ_HOLD" for o in orders)
    assert not any(o.signal_type == SignalType.BUY and o.ticker == "LIQ_HOLD" for o in orders)
    assert positions["LIQ_STRONG"].status == PositionStatus.ACCUMULATING
    assert any(o.signal_type == SignalType.BUY and o.ticker == "LIQ_STRONG" for o in orders)
    assert not any(o.signal_type == SignalType.SELL and o.ticker == "LIQ_STRONG" for o in orders)


def test_non_tradeable_blocked_even_with_top_fms():
    scores = {"STAR": 10.0, "PEER": 5.0}
    fms = _fms(scores)
    fms["Tradeable"] = pd.Series({"STAR": False, "PEER": True})
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    engine = StrategyEngine(
        max_positions=100, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    orders = engine.get_orders(day, {}, fms, data_map, cash_balance=1e12)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "STAR" not in buy_tickers
    assert "PEER" in buy_tickers
