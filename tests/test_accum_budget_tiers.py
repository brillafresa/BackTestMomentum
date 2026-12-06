"""
Harness: daily ACCUM buy budgets by absolute FMS cuts (Momentum UI parity).

Purpose
-------
Prove that ``StrategyEngine._get_target_value`` maps pure FMS (+ Tradeable)
to 500k / 300k / 0 using the same cuts as Momentum ``classify_fms_action``
(7.5 / 4.5 / exit 0.75). Cohort rank / median is not used.

How to run
----------
From repo root (no network / no DataFetcher)::

    python -m pytest tests/test_accum_budget_tiers.py -q

Contract
--------
- FMS >= 7.5 and Tradeable → 500,000 KRW
- FMS >= 4.5 (and < 7.5) and Tradeable → 300,000 KRW
- Else (incl. 0.75 <= FMS < 4.5, or Tradeable False with FMS >= 0.75) → 0
- Missing / non-finite FMS → 0
"""

from __future__ import annotations

from typing import Dict, Set

import pandas as pd

from src.logic.strategy import StrategyEngine


def _fms(scores: Dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({"FMS": scores}).sort_values("FMS", ascending=False)


def test_absolute_cut_500k_at_and_above_7_5() -> None:
    fms = _fms({"A": 7.5, "B": 8.0, "C": 7.49})
    engine = StrategyEngine()
    accum: Set[str] = {"A", "B", "C"}
    assert engine._get_target_value("A", fms, accum) == 500_000.0
    assert engine._get_target_value("B", fms, accum) == 500_000.0
    assert engine._get_target_value("C", fms, accum) == 300_000.0


def test_absolute_cut_300k_band() -> None:
    fms = _fms({"A": 4.5, "B": 6.0, "C": 4.49})
    engine = StrategyEngine()
    accum = set(fms.index)
    assert engine._get_target_value("A", fms, accum) == 300_000.0
    assert engine._get_target_value("B", fms, accum) == 300_000.0
    assert engine._get_target_value("C", fms, accum) == 0.0


def test_hold_band_and_below_exit_cut_get_zero_budget() -> None:
    fms = _fms({"HOLD": 3.0, "EXIT": 1.0})
    engine = StrategyEngine()
    assert engine._get_target_value("HOLD", fms, {"HOLD"}) == 0.0
    assert engine._get_target_value("EXIT", fms, {"EXIT"}) == 0.0


def test_non_tradeable_never_positive_budget_even_if_above_500k_cut() -> None:
    fms = _fms({"STRONG": 5.0, "DEAD": 9.0})
    fms["Tradeable"] = pd.Series({"STRONG": True, "DEAD": False})
    engine = StrategyEngine()
    assert engine._get_target_value("DEAD", fms, {"STRONG", "DEAD"}) == 0.0
    assert engine._get_target_value("DEAD", fms, {"DEAD"}) == 0.0
    assert engine._get_target_value("STRONG", fms, {"STRONG", "DEAD"}) == 300_000.0


def test_missing_fms_row_gets_zero() -> None:
    fms = _fms({"PEER": 10.0})
    engine = StrategyEngine()
    assert engine._get_target_value("ORPHAN", fms, set()) == 0.0


def test_cohort_size_irrelevant_only_absolute_fms() -> None:
    """Many peers do not change budget; only this ticker's FMS matters."""
    scores = {f"U{i}": 9.0 for i in range(1, 20)}
    scores["WEAK"] = 3.0
    scores["MID"] = 5.0
    fms = _fms(scores)
    accum = set(scores)
    engine = StrategyEngine()
    assert engine._get_target_value("WEAK", fms, accum) == 0.0
    assert engine._get_target_value("MID", fms, accum) == 300_000.0
    assert engine._get_target_value("U1", fms, accum) == 500_000.0
