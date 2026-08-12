"""Harness: production entry gate blocks high-Vol20 new admits (isolation)."""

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


def _fms_with_vol(scores: Dict[str, float], vols: Dict[str, float]) -> pd.DataFrame:
    rows = {
        t: {"FMS": scores[t], "Vol20_Ann": vols.get(t, 0.2)} for t in scores
    }
    return pd.DataFrame.from_dict(rows, orient="index").sort_values(
        "FMS", ascending=False
    )


def test_production_gate_skips_high_vol_but_admits_calm() -> None:
    scores = {f"T{i:02d}": float(100 - i) for i in range(1, 25)}
    vols = {t: 0.2 for t in scores}
    vols["T01"] = 0.90  # would be #1 by FMS but too volatile
    fms = _fms_with_vol(scores, vols)
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    engine = StrategyEngine(max_positions=100)  # production gate
    orders = engine.get_orders(day, {}, fms, data_map, cash_balance=1e12)
    buys = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "T01" not in buys
    assert "T02" in buys


def test_gate_none_admits_high_vol() -> None:
    scores = {"HOT": 99.0, "COLD": 50.0}
    fms = _fms_with_vol(scores, {"HOT": 0.90, "COLD": 0.2})
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    engine = StrategyEngine(
        max_positions=100, entry_gate=EntryGateConfig(gate_id=GATE_NONE)
    )
    orders = engine.get_orders(day, {}, fms, data_map, cash_balance=1e12)
    buys = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "HOT" in buys
