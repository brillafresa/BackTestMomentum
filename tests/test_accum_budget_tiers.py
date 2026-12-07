"""
Harness: daily ACCUM buy budgets by absolute FMS cuts.

Purpose
-------
Prove that ``StrategyEngine._get_target_value`` maps pure FMS (+ Tradeable)
to the per-tier daily budget using absolute FMS cuts (7.5 / 4.5, trend exit
1.5). Cohort rank / median is not used.

v1.20.0 baseline (v1.15.x amounts restored): the *high* FMS tier (>= 7.5)
gets 300,000 KRW and the *mid* FMS tier (4.5 <= FMS < 7.5) gets 200,000 KRW.
Amounts live in ``ACCUM_BUDGET_*_FMS_KRW`` constants (tier-named, amount-free)
so they can be tuned without renaming anything.

How to run
----------
From repo root (no network / no DataFetcher)::

    python -m pytest tests/test_accum_budget_tiers.py -q

Contract
--------
- FMS >= 7.5 and Tradeable → 300,000 KRW (high FMS tier)
- FMS >= 4.5 (and < 7.5) and Tradeable → 200,000 KRW (mid FMS tier)
- Else (incl. 1.5 <= FMS < 4.5, or Tradeable False with FMS >= 1.5) → 0
- Missing / non-finite FMS → 0
- Baseline guards: FMS cuts 7.5 / 4.5 / exit 1.5, liquidation pace
  (small 200k/day, large 1/20), hard/trailing stops, production gate_none.
"""

from __future__ import annotations

from typing import Dict, Set

import pandas as pd

from src.logic.entry_gate import GATE_NONE, EntryGateConfig
from src.logic.strategy import StrategyEngine

HIGH_TIER_KRW = 300_000.0  # FMS >= 7.5
MID_TIER_KRW = 200_000.0  # 4.5 <= FMS < 7.5


def _fms(scores: Dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({"FMS": scores}).sort_values("FMS", ascending=False)


def test_high_fms_tier_at_and_above_7_5() -> None:
    fms = _fms({"A": 7.5, "B": 8.0, "C": 7.49})
    engine = StrategyEngine()
    accum: Set[str] = {"A", "B", "C"}
    assert engine._get_target_value("A", fms, accum) == HIGH_TIER_KRW
    assert engine._get_target_value("B", fms, accum) == HIGH_TIER_KRW
    assert engine._get_target_value("C", fms, accum) == MID_TIER_KRW


def test_mid_fms_tier_band() -> None:
    fms = _fms({"A": 4.5, "B": 6.0, "C": 4.49})
    engine = StrategyEngine()
    accum = set(fms.index)
    assert engine._get_target_value("A", fms, accum) == MID_TIER_KRW
    assert engine._get_target_value("B", fms, accum) == MID_TIER_KRW
    assert engine._get_target_value("C", fms, accum) == 0.0


def test_hold_band_and_below_exit_cut_get_zero_budget() -> None:
    fms = _fms({"HOLD": 3.0, "EXIT": 1.0})
    engine = StrategyEngine()
    assert engine._get_target_value("HOLD", fms, {"HOLD"}) == 0.0
    assert engine._get_target_value("EXIT", fms, {"EXIT"}) == 0.0


def test_non_tradeable_never_positive_budget_even_if_in_high_tier() -> None:
    fms = _fms({"STRONG": 5.0, "DEAD": 9.0})
    fms["Tradeable"] = pd.Series({"STRONG": True, "DEAD": False})
    engine = StrategyEngine()
    assert engine._get_target_value("DEAD", fms, {"STRONG", "DEAD"}) == 0.0
    assert engine._get_target_value("DEAD", fms, {"DEAD"}) == 0.0
    assert engine._get_target_value("STRONG", fms, {"STRONG", "DEAD"}) == MID_TIER_KRW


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
    assert engine._get_target_value("MID", fms, accum) == MID_TIER_KRW
    assert engine._get_target_value("U1", fms, accum) == HIGH_TIER_KRW


# --- constants / baseline guards ---


def test_tier_budget_constants_values() -> None:
    assert StrategyEngine.ACCUM_BUDGET_HIGH_FMS_KRW == HIGH_TIER_KRW
    assert StrategyEngine.ACCUM_BUDGET_MID_FMS_KRW == MID_TIER_KRW
    assert StrategyEngine.FMS_CUT_ACCUM_HIGH == 7.5
    assert StrategyEngine.FMS_CUT_ACCUM_MID == 4.5


def test_budget_constants_do_not_embed_amounts_in_names() -> None:
    """Tunable amounts must not be encoded in identifier names (e.g. *_500K)."""
    import re

    names = [n for n in dir(StrategyEngine) if n.startswith(("FMS_CUT", "ACCUM_BUDGET"))]
    assert names, "expected FMS_CUT_* / ACCUM_BUDGET_* constants"
    for name in names:
        assert not re.search(r"\d+K\b", name), name
    for legacy in ("FMS_CUT_500K", "FMS_CUT_300K", "ACCUM_BUDGET_HIGH", "ACCUM_BUDGET_MID"):
        assert not hasattr(StrategyEngine, legacy), legacy


def test_baseline_exit_and_liquidation_pace() -> None:
    """v1.20.0 restores the v1.15.x exit cut and liquidation pace."""
    assert StrategyEngine.FMS_CUT_EXIT == 1.5
    assert StrategyEngine.LIQ_SMALL_DAILY_KRW == 200_000.0
    assert StrategyEngine.LIQ_LARGE_SLICE_DAYS == 20


def test_fixed_items_unchanged() -> None:
    assert StrategyEngine.HARD_STOP_MULT == 0.88
    assert StrategyEngine.TRAIL_ACTIVATION_MULT == 1.07
    assert StrategyEngine.TRAIL_TRIGGER_MULT == 0.93
    assert StrategyEngine.TRAIL_MEDIAN_WINDOW == 3
    assert StrategyEngine.NEW_ENTRY_RANK_LIMIT == 20
    assert EntryGateConfig.production().gate_id == GATE_NONE
