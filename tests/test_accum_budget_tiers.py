"""
Harness: daily accumulation budget tiers by Naive Kelly.

Purpose
-------
Prove that ``StrategyEngine._get_target_value`` sizes ACCUM buys by
Naive Kelly (μ/σ² of last 20 daily Close returns), not by FMS.
FMS admit / rescue / cash buy-priority are out of scope here.

How to run
----------
From repo root (no network / no DataFetcher)::

    python -m pytest tests/test_accum_budget_tiers.py -q

Full isolation suite::

    python -m pytest tests/ -q

Contract
--------
- Universe Naive-Kelly rank 1..10 → 300,000 KRW
- Else, among ACCUMULATING cohort (include ticker): Kelly >= median → 200,000
- Else (bottom half / invalid Kelly) → 100,000

Mock OHLCV is built in-process (synthetic Close paths); shared fixtures under
``tests/fixtures/`` are not required for these unit cases.
"""

from __future__ import annotations

from typing import Dict, List, Set

import numpy as np
import pandas as pd

from src.logic.naive_kelly import (
    naive_kelly_from_close,
    naive_kelly_map,
    universe_naive_kelly_ranks,
)
from src.logic.strategy import StrategyEngine


def _closes_from_returns(rets: List[float], start: float = 100.0) -> pd.Series:
    prices = [start]
    for r in rets:
        prices.append(prices[-1] * (1.0 + r))
    idx = pd.bdate_range("2020-01-01", periods=len(prices))
    return pd.Series(prices, index=idx, dtype=float)


def _ohlcv_from_rets(rets: List[float]) -> pd.DataFrame:
    close = _closes_from_returns(rets)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close,
            "Low": close,
            "Close": close,
            "Volume": 1_000_000.0,
        },
        index=close.index,
    )


def _alt_rets(mean: float, amp: float, n: int = 20) -> List[float]:
    """Deterministic returns with mean≈mean and sample var driven by amp."""
    return [mean + (amp if i % 2 == 0 else -amp) for i in range(n)]


def test_naive_kelly_mean_over_var():
    rets = [0.01] * 20
    close = _closes_from_returns(rets)
    assert np.isnan(naive_kelly_from_close(close))

    rets2 = _alt_rets(0.01, 0.002)
    k2 = naive_kelly_from_close(_closes_from_returns(rets2))
    assert np.isfinite(k2)
    assert k2 > 0
    # mean≈0.01, sample var of ±amp series = amp^2 * n/(n-1)
    expected_var = (0.002 ** 2) * 20 / 19
    assert abs(k2 - (0.01 / expected_var)) < 1e-9


def test_universe_top10_naive_kelly_gets_300k():
    data_map: Dict[str, pd.DataFrame] = {}
    for i in range(1, 12):
        # weaker Kelly as i grows (same mean, larger amp → larger var)
        data_map[f"U{i}"] = _ohlcv_from_rets(_alt_rets(0.01, 0.002 + 0.0005 * i))
    data_map["A"] = _ohlcv_from_rets(_alt_rets(0.03, 0.001))

    fms = pd.DataFrame({"FMS": {t: 1.0 for t in data_map}})
    kelly = naive_kelly_map(data_map, data_map.keys())
    ranks = universe_naive_kelly_ranks(kelly, fms.index)
    assert ranks["A"] == 1.0

    engine = StrategyEngine()
    assert engine._get_target_value("A", kelly, ranks, {"A"}) == 300_000.0


def test_outside_top10_top_half_accum_gets_200k():
    data_map: Dict[str, pd.DataFrame] = {}
    for i in range(1, 11):
        data_map[f"U{i}"] = _ohlcv_from_rets(_alt_rets(0.05, 0.001 + 0.0001 * i))
    # ACCUM cohort A>B>C>D by Kelly; all weaker than U*
    data_map["A"] = _ohlcv_from_rets(_alt_rets(0.02, 0.002))
    data_map["B"] = _ohlcv_from_rets(_alt_rets(0.015, 0.002))
    data_map["C"] = _ohlcv_from_rets(_alt_rets(0.01, 0.002))
    data_map["D"] = _ohlcv_from_rets(_alt_rets(0.005, 0.002))

    fms = pd.DataFrame({"FMS": {t: 1.0 for t in data_map}})
    kelly = naive_kelly_map(data_map, data_map.keys())
    ranks = universe_naive_kelly_ranks(kelly, fms.index)
    for t in ("A", "B", "C", "D"):
        assert ranks[t] > 10

    engine = StrategyEngine()
    accum: Set[str] = {"A", "B", "C", "D"}
    assert engine._get_target_value("B", kelly, ranks, accum) == 200_000.0
    assert engine._get_target_value("A", kelly, ranks, accum) == 200_000.0


def test_outside_top10_bottom_half_accum_gets_100k():
    data_map: Dict[str, pd.DataFrame] = {}
    for i in range(1, 11):
        data_map[f"U{i}"] = _ohlcv_from_rets(_alt_rets(0.05, 0.001 + 0.0001 * i))
    data_map["A"] = _ohlcv_from_rets(_alt_rets(0.02, 0.002))
    data_map["B"] = _ohlcv_from_rets(_alt_rets(0.015, 0.002))
    data_map["C"] = _ohlcv_from_rets(_alt_rets(0.01, 0.002))
    data_map["D"] = _ohlcv_from_rets(_alt_rets(0.005, 0.002))

    fms = pd.DataFrame({"FMS": {t: 1.0 for t in data_map}})
    kelly = naive_kelly_map(data_map, data_map.keys())
    ranks = universe_naive_kelly_ranks(kelly, fms.index)
    engine = StrategyEngine()
    accum = {"A", "B", "C", "D"}
    assert engine._get_target_value("C", kelly, ranks, accum) == 100_000.0
    assert engine._get_target_value("D", kelly, ranks, accum) == 100_000.0


def test_invalid_naive_kelly_gets_100k():
    short = _ohlcv_from_rets([0.01] * 5)
    flat = _ohlcv_from_rets([0.0] * 20)
    data_map: Dict[str, pd.DataFrame] = {
        "SHORT": short,
        "FLAT": flat,
        "PEER": _ohlcv_from_rets(_alt_rets(0.01, 0.002)),
    }
    for i in range(1, 12):
        data_map[f"U{i}"] = _ohlcv_from_rets(_alt_rets(0.04, 0.001 + 0.0001 * i))

    fms = pd.DataFrame({"FMS": {t: 1.0 for t in data_map}})
    kelly = naive_kelly_map(data_map, data_map.keys())
    ranks = universe_naive_kelly_ranks(kelly, fms.index)
    engine = StrategyEngine()
    assert engine._get_target_value("SHORT", kelly, ranks, {"PEER", "SHORT"}) == 100_000.0
    assert engine._get_target_value("FLAT", kelly, ranks, {"PEER", "FLAT"}) == 100_000.0


def test_fms_no_longer_drives_budget_tiers():
    """High FMS but weak Kelly → 100k; low FMS but strong Kelly in top-10 → 300k."""
    data_map: Dict[str, pd.DataFrame] = {}
    for i in range(1, 11):
        data_map[f"U{i}"] = _ohlcv_from_rets(_alt_rets(0.01, 0.01 + 0.001 * i))
    data_map["STAR"] = _ohlcv_from_rets(_alt_rets(0.04, 0.001))
    data_map["WEAK"] = _ohlcv_from_rets(_alt_rets(-0.01, 0.05))
    data_map["PEER"] = _ohlcv_from_rets(_alt_rets(0.02, 0.002))

    fms = pd.DataFrame(
        {
            "FMS": {
                **{f"U{i}": float(i) for i in range(1, 11)},
                "STAR": -999.0,
                "WEAK": 100.0,
                "PEER": 50.0,
            }
        }
    )
    kelly = naive_kelly_map(data_map, data_map.keys())
    ranks = universe_naive_kelly_ranks(kelly, fms.index)
    assert ranks["STAR"] <= 10
    assert ranks["WEAK"] > 10

    engine = StrategyEngine()
    assert engine._get_target_value("STAR", kelly, ranks, {"STAR"}) == 300_000.0
    assert (
        engine._get_target_value("WEAK", kelly, ranks, {"PEER", "WEAK"}) == 100_000.0
    )
