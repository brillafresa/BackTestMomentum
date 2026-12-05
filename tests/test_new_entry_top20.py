"""
Harness: new-entry Top20 + Tradeable gate (Momentum v5.1.0).

Purpose
-------
Lock ``StrategyEngine._append_new_entries``:

- Candidate must rank ≤20 by pure FMS among (ACCUM ∪ same-day admits ∪ cand)
- ``Tradeable == False`` blocks admits even with top FMS
- Missing ``Tradeable`` column → treated as tradeable (OHLC-less / unevaluated)

How to run
----------
From repo root (no network / no DataFetcher)::

    python -m pytest tests/test_new_entry_top20.py -q
"""

from __future__ import annotations

from typing import Dict

import pandas as pd

from src.logic.strategy import Position, PositionStatus, SignalType, StrategyEngine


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


def test_empty_book_admits_at_most_20_by_combined_rank():
    """
    Empty ACCUMULATING book → up to 20 highest-FMS non-accum may enter.
    BUY orders only for positive daily budget (cohort top half); bottom half
    of the admit cohort correctly gets tv=0 and must not appear as buys.
    """
    scores = {f"T{i:02d}": float(100 - i) for i in range(1, 31)}
    fms = _fms(scores)
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    engine = StrategyEngine(max_positions=100)
    orders = engine.get_orders(day, {}, fms, data_map, cash_balance=1e12)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "T01" in buy_tickers
    # T01..T20 admit cohort median ≈ 89.5 → T01..T10 buy; T11..T20 tv=0
    assert "T10" in buy_tickers
    assert "T11" not in buy_tickers
    assert "T20" not in buy_tickers
    assert "T21" not in buy_tickers
    assert "T30" not in buy_tickers
    assert buy_tickers <= {f"T{i:02d}" for i in range(1, 21)}


def test_combined_rank_blocks_weak_candidates_when_book_already_strong():
    """
    Hold T01..T05 (best FMS). Combined top-20 fills with T06..T20 only;
    T21+ cannot enter even though they are top-20 of the non-accum pool alone.
    Buys require tv>0 (cohort top half among ACCUM ∪ admits).
    """
    scores = {f"T{i:02d}": float(100 - i) for i in range(1, 30)}
    fms = _fms(scores)
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    positions = {f"T{i:02d}": _accum(f"T{i:02d}") for i in range(1, 6)}
    engine = StrategyEngine(max_positions=100)
    orders = engine.get_orders(day, positions, fms, data_map, cash_balance=1e12)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "T06" in buy_tickers
    assert "T10" in buy_tickers
    assert "T20" not in buy_tickers  # admitted rank OK but ACCUM cohort bottom half
    assert "T21" not in buy_tickers
    assert "T25" not in buy_tickers


def test_weak_candidate_rejected_when_twenty_stronger_accumulating():
    """If 20 ACCUMULATING already outrank a candidate, that candidate cannot enter."""
    scores = {f"H{i:02d}": float(200 - i) for i in range(1, 21)}  # H01..H20
    scores["WEAK"] = 1.0
    fms = _fms(scores)
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    positions = {f"H{i:02d}": _accum(f"H{i:02d}") for i in range(1, 21)}
    engine = StrategyEngine(max_positions=100)
    orders = engine.get_orders(day, positions, fms, data_map, cash_balance=1e12)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "WEAK" not in buy_tickers


def test_strong_candidate_enters_even_with_fullish_strong_book():
    """Candidate with FMS above the book still ranks ≤20 and may enter."""
    scores = {f"H{i:02d}": float(50 - i) for i in range(1, 16)}  # 15 held
    scores["STAR"] = 100.0
    fms = _fms(scores)
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    positions = {f"H{i:02d}": _accum(f"H{i:02d}") for i in range(1, 16)}
    engine = StrategyEngine(max_positions=100)
    orders = engine.get_orders(day, positions, fms, data_map, cash_balance=1e12)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "STAR" in buy_tickers


def test_liquidating_can_restart_if_combined_top20():
    scores = {"LIQ": 50.0, "NEW": 40.0, "WEAK": 1.0}
    fms = _fms(scores)
    data_map = {t: _ohlcv(close=50.0) for t in scores}
    day = next(iter(data_map.values())).index[-1]
    positions = {
        "LIQ": Position(
            "LIQ",
            shares=10,
            avg_price=40.0,
            total_invested=400.0,
            highest_3d_median=40.0,
            status=PositionStatus.LIQUIDATING,
            liquidation_start_shares=10,
            liquidation_start_total_val=500_000.0,
        )
    }
    engine = StrategyEngine(max_positions=100)
    engine.get_orders(day, positions, fms, data_map, cash_balance=1e12)
    assert positions["LIQ"].status == PositionStatus.ACCUMULATING


def test_non_tradeable_blocked_even_with_top_fms():
    """Momentum v5.1.0: Tradeable=False blocks new admits regardless of FMS."""
    from src.logic.entry_gate import EntryGateConfig, GATE_NONE

    scores = {"STAR": 100.0, "PEER": 50.0}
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
