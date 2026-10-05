"""
Harness: daily accumulation budget tiers (FMS ranks).

Purpose
-------
Prove that ``StrategyEngine._get_target_value`` sizes ACCUM buys by
universe FMS rank / ACCUMULATING-cohort FMS median (not Naive Kelly).

How to run
----------
From repo root (no network / no DataFetcher)::

    python -m pytest tests/test_accum_budget_tiers.py -q

Contract
--------
- Universe FMS rank 1..10 → 300,000 KRW
- Else, among ACCUMULATING cohort (include ticker): FMS >= median → 200,000
- Else (bottom half of ACCUMULATING, incl. -999) → 0 (no daily buy; stay ACCUM)
"""

from __future__ import annotations

from typing import Dict, Set

import pandas as pd

from src.logic.strategy import StrategyEngine


def _fms(scores: Dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({"FMS": scores}).sort_values("FMS", ascending=False)


def _ranks(fms: pd.DataFrame) -> pd.Series:
    return fms["FMS"].rank(ascending=False, method="min")


def test_universe_top10_gets_300k_even_if_would_be_bottom_half():
    # Single ACCUMULATING name that is also universe rank 1
    fms = _fms({"A": 10.0})
    engine = StrategyEngine()
    tv = engine._get_target_value("A", fms, _ranks(fms), {"A"})
    assert tv == 300_000.0


def test_outside_top10_top_half_accum_gets_200k():
    # 4 ACCUMULATING: FMS 40,30,20,10 — median = 25; B=30 is top half; ranks 11+
    scores = {f"U{i}": float(100 - i) for i in range(1, 15)}  # U1..U10 take ranks 1..10
    scores.update({"A": 40.0, "B": 30.0, "C": 20.0, "D": 10.0})
    fms = _fms(scores)
    ranks = _ranks(fms)
    assert ranks["B"] > 10
    engine = StrategyEngine()
    accum: Set[str] = {"A", "B", "C", "D"}
    assert engine._get_target_value("B", fms, ranks, accum) == 200_000.0
    assert engine._get_target_value("A", fms, ranks, accum) == 200_000.0


def test_outside_top10_bottom_half_accum_gets_0():
    scores = {f"U{i}": float(100 - i) for i in range(1, 15)}
    scores.update({"A": 40.0, "B": 30.0, "C": 20.0, "D": 10.0})
    fms = _fms(scores)
    ranks = _ranks(fms)
    engine = StrategyEngine()
    accum = {"A", "B", "C", "D"}
    assert engine._get_target_value("C", fms, ranks, accum) == 0.0
    assert engine._get_target_value("D", fms, ranks, accum) == 0.0


def test_minus_999_in_accum_bottom_half_gets_0():
    scores = {f"U{i}": float(100 - i) for i in range(1, 12)}
    scores.update({"STRONG": 5.0, "DEAD": -999.0})
    fms = _fms(scores)
    ranks = _ranks(fms)
    engine = StrategyEngine()
    assert engine._get_target_value("DEAD", fms, ranks, {"STRONG", "DEAD"}) == 0.0


def test_positive_fms_no_longer_enough_alone_for_200k():
    """Former rule used FMS>0 → 200k; weak vs ACCUMULATING peers → 0."""
    scores = {f"U{i}": float(50 - i) for i in range(1, 12)}  # top10 universe
    scores.update({"PEER": 10.0, "WEAK_POS": 0.5})
    fms = _fms(scores)
    ranks = _ranks(fms)
    assert ranks["WEAK_POS"] > 10
    assert float(fms.loc["WEAK_POS", "FMS"]) > 0
    engine = StrategyEngine()
    assert engine._get_target_value("WEAK_POS", fms, ranks, {"PEER", "WEAK_POS"}) == 0.0


def test_outside_top10_unknown_ticker_without_fms_row_uses_default_cohort():
    """Ticker missing from FMS frame still forms a 1-name cohort via default -999.

    Defensive ``if not vals`` → 0 remains for the unreachable empty-vals path;
    practical missing-row case is self-median → 200k (unchanged rank/cohort math).
    """
    fms = _fms({"PEER": 10.0})
    ranks = _ranks(fms)
    engine = StrategyEngine()
    # ORPHAN not in frame → fms_val default -999, alone in cohort → median -999 → 200k
    assert engine._get_target_value("ORPHAN", fms, ranks, set()) == 200_000.0
