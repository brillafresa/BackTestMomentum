"""Harness: injectable new_entry_rank_limit (reset R1) under S0 gate_none."""

from __future__ import annotations

from typing import Dict

import pandas as pd

from src.logic.entry_gate import EntryGateConfig, GATE_NONE
from src.logic.strategy import SignalType, StrategyEngine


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
    rows = {t: {"FMS": scores[t], "Vol20_Ann": 0.2} for t in scores}
    return pd.DataFrame.from_dict(rows, orient="index").sort_values(
        "FMS", ascending=False
    )


def test_s0_top20_admits_high_rank_names() -> None:
    scores = {f"T{i:02d}": float(100 - i) for i in range(1, 25)}
    engine = StrategyEngine(entry_gate=EntryGateConfig(gate_id=GATE_NONE))
    assert engine.new_entry_rank_limit == 20
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    orders = engine.get_orders(
        day, {}, _fms(scores), data_map, cash_balance=1e12
    )
    buys = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "T01" in buys
    assert "T20" in buys


def test_r1_top10_rejects_outside_limit() -> None:
    scores = {f"T{i:02d}": float(100 - i) for i in range(1, 25)}
    engine = StrategyEngine(
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
        new_entry_rank_limit=10,
    )
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    orders = engine.get_orders(
        day, {}, _fms(scores), data_map, cash_balance=1e12
    )
    buys = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "T01" in buys
    assert "T10" in buys
    assert "T11" not in buys
    assert "T20" not in buys
