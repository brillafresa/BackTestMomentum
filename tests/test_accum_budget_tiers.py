"""
Harness: daily accumulation budget tiers (ACCUM cohort FMS).

Purpose
-------
Prove that ``StrategyEngine._get_target_value`` sizes ACCUM buys by
**ACCUMULATING-cohort** FMS rank / median (not universe-wide top-10).

Cohort = current ACCUMULATING names (caller excludes LIQUIDATING) plus
the ticker under consideration (same-day admits included by caller).

How to run
----------
From repo root (no network / no DataFetcher)::

    python -m pytest tests/test_accum_budget_tiers.py -q

Contract
--------
- Cohort FMS top 10 (FMS desc, ticker asc tie-break) → 300,000 KRW
- Else, FMS >= cohort median → 200,000 KRW
- Else (below median) → 0 (no daily buy; stay ACCUM)
- Tradeable == False → 0 even with high pure FMS
- Cohort size ≤ 10 with valid FMS → all get 300k (each in top-10 cut)
"""

from __future__ import annotations

from typing import Dict, Set

import pandas as pd

from src.logic.strategy import StrategyEngine


def _fms(scores: Dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({"FMS": scores}).sort_values("FMS", ascending=False)


def test_small_cohort_all_valid_get_300k_even_if_not_universe_top10() -> None:
    """Universe fillers occupy global top scores; ACCUM cohort of 4 still all 300k."""
    scores = {f"U{i}": float(200 - i) for i in range(1, 11)}
    scores.update({"A": 40.0, "B": 30.0, "C": 20.0, "D": 10.0})
    fms = _fms(scores)
    engine = StrategyEngine()
    accum: Set[str] = {"A", "B", "C", "D"}
    for t in accum:
        assert engine._get_target_value(t, fms, accum) == 300_000.0


def test_single_accum_and_higher_candidate_both_300k() -> None:
    """1 ACCUM + stronger new name → cohort of 2 → both 300k (drought fix)."""
    fms = _fms({"HELD": 5.0, "NEW": 9.0})
    engine = StrategyEngine()
    assert engine._get_target_value("HELD", fms, {"HELD"}) == 300_000.0
    assert engine._get_target_value("NEW", fms, {"HELD"}) == 300_000.0


def test_cohort_top10_of_large_set_gets_300k() -> None:
    scores = {f"T{i}": float(i) for i in range(1, 15)}
    fms = _fms(scores)
    accum = set(scores)
    engine = StrategyEngine()
    for i in range(5, 15):
        assert engine._get_target_value(f"T{i}", fms, accum) == 300_000.0


def test_outside_cohort_top10_at_or_above_median_gets_200k() -> None:
    """
    Ties create a 200k band: five 100s + nine 50s (n=14).
    Top-10 cut takes five 100s + five 50s → 300k;
    remaining four 50s are outside top-10 but 50 >= median 50 → 200k.
    """
    scores = {f"H{i}": 100.0 for i in range(5)}
    scores.update({f"M{i}": 50.0 for i in range(9)})
    fms = _fms(scores)
    accum = set(scores)
    engine = StrategyEngine()
    tv_m = [engine._get_target_value(f"M{i}", fms, accum) for i in range(9)]
    tv_h = [engine._get_target_value(f"H{i}", fms, accum) for i in range(5)]
    assert all(v == 300_000.0 for v in tv_h)
    assert sorted(tv_m) == [200_000.0] * 4 + [300_000.0] * 5


def test_outside_cohort_top10_below_median_gets_0() -> None:
    scores = {f"T{i}": float(i) for i in range(1, 15)}
    fms = _fms(scores)
    accum = set(scores)
    engine = StrategyEngine()
    for i in range(1, 5):
        assert engine._get_target_value(f"T{i}", fms, accum) == 0.0


def test_non_tradeable_never_positive_budget() -> None:
    fms = _fms({"STRONG": 5.0, "DEAD": 9.0})
    fms["Tradeable"] = pd.Series({"STRONG": True, "DEAD": False})
    engine = StrategyEngine()
    assert engine._get_target_value("DEAD", fms, {"STRONG", "DEAD"}) == 0.0
    assert engine._get_target_value("DEAD", fms, {"DEAD"}) == 0.0


def test_missing_fms_row_gets_zero() -> None:
    fms = _fms({"PEER": 10.0})
    engine = StrategyEngine()
    assert engine._get_target_value("ORPHAN", fms, set()) == 0.0


def test_universe_rank_ignored_for_300k() -> None:
    """High global FMS fillers in cohort: only cohort top-10 get 300k."""
    scores = {f"U{i}": float(200 - i) for i in range(1, 12)}
    scores.update({"WEAK": 0.5, "PEER": 10.0})
    accum = {f"U{i}" for i in range(1, 12)} | {"WEAK", "PEER"}
    fms = _fms(scores)
    engine = StrategyEngine()
    assert engine._get_target_value("WEAK", fms, accum) == 0.0
    assert engine._get_target_value("PEER", fms, accum) == 0.0
    assert engine._get_target_value("U1", fms, accum) == 300_000.0
