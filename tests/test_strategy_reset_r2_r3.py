"""Harness: R2 bottom bucket + R3 entry cool-down under S0 gate_none."""

from __future__ import annotations

from typing import Dict

import pandas as pd

from src.logic.entry_gate import EntryGateConfig, GATE_NONE
from src.logic.strategy import BuyLot, Position, PositionStatus, SignalType, StrategyEngine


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


def test_r2_bottom_bucket_zero_skips_weak_accum_buy() -> None:
    # Universe ranks: many names so ACCUM LOW is outside top-10 → bottom bucket.
    scores = {f"U{i:02d}": float(100 - i) for i in range(1, 16)}
    scores["HIGH"] = 50.0  # mid pack, above ACCUM median
    scores["LOW"] = 1.0  # below ACCUM median, rank >> 10
    day = pd.Timestamp("2024-03-15")
    positions = {
        "HIGH": Position(
            "HIGH",
            shares=10,
            avg_price=50.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=day - pd.Timedelta(days=30), price=50.0, shares=10)],
        ),
        "LOW": Position(
            "LOW",
            shares=10,
            avg_price=50.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=day - pd.Timedelta(days=30), price=50.0, shares=10)],
        ),
    }
    data_map = {t: _ohlcv() for t in scores}
    fms = _fms(scores)
    ranks = fms["FMS"].rank(ascending=False, method="min")
    engine = StrategyEngine(
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
        bottom_bucket_krw=0.0,
        new_entry_rank_limit=20,
    )
    assert engine._get_target_value("LOW", fms, ranks, {"HIGH", "LOW"}) == 0.0
    assert engine._get_target_value("HIGH", fms, ranks, {"HIGH", "LOW"}) == 200_000.0
    orders = engine.get_orders(
        day, positions, fms, data_map, cash_balance=1e12
    )
    buys = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "LOW" not in buys
    assert "HIGH" in buys


def test_r3_cooldown_blocks_repeat_buy_not_first_admit() -> None:
    scores = {f"T{i:02d}": float(100 - i) for i in range(1, 5)}
    data_map = {t: _ohlcv() for t in scores}
    day = next(iter(data_map.values())).index[-1]
    # Existing ACCUM within cool-down window
    positions = {
        "OLD": Position(
            "OLD",
            shares=5,
            avg_price=50.0,
            status=PositionStatus.ACCUMULATING,
            lots=[BuyLot(date=day - pd.Timedelta(days=1), price=50.0, shares=5)],
        )
    }
    scores["OLD"] = 95.0
    engine = StrategyEngine(
        entry_gate=EntryGateConfig(gate_id=GATE_NONE),
        entry_cooldown_days=3,
        new_entry_rank_limit=20,
    )
    assert engine._in_entry_cooldown(positions["OLD"], day) is True
    orders = engine.get_orders(
        day, positions, _fms(scores), data_map, cash_balance=1e12
    )
    buys = {o.ticker for o in orders if o.signal_type == SignalType.BUY}
    assert "OLD" not in buys
    # Fresh names can still be admitted (first buy)
    assert any(t.startswith("T") for t in buys)
