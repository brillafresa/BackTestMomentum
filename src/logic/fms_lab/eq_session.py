"""Entry-quality epic session budgets (extends FMS lab fold seal)."""

from __future__ import annotations

from typing import Any, Dict

from src.logic.fms_lab.session import (
    BUDGETS as FMS_BUDGETS,
    FOLD_SEAL,
    FOLDS,
    LabSession,
    MARGINS as FMS_MARGINS,
)

# Track-specific overlays applied when constructing / saving EQ sessions.
EQ_TRACK_BUDGETS: Dict[str, Dict[str, int]] = {
    "t1": {
        "max_ranking_trials": 5,
        "early_stop_no_improve": 5,
        "max_strategy_bt": 4,
        "max_panel_builds": 1,
    },
    "t2": {
        "max_ranking_trials": 20,
        "early_stop_no_improve": 20,
        "max_strategy_bt": 8,
        "max_panel_builds": 1,
    },
    "t3": {
        "max_ranking_trials": 80,
        "early_stop_no_improve": 40,
        "max_strategy_bt": 8,
        "max_panel_builds": 1,
    },
    "t4": {
        "max_ranking_trials": 80,
        "early_stop_no_improve": 40,
        "max_strategy_bt": 8,
        "max_panel_builds": 1,
    },
}

EQ_MARGINS: Dict[str, float] = {
    **FMS_MARGINS,
    # T2 Gate B': hit_m7 must improve (lower is better) by this many points
    "min_hit_m7_improve_gate": 0.01,
    # Top20∩pass y_20 mean vs ungated Top20: worsen at most 0.5%p
    "max_top20_y20_worsen_gate": 0.005,
    # Require enough survivors in Top20∩pass (avoid vacuous empty gates)
    "min_top20_pass_n": 5.0,
}


def eq_budgets_for_track(track: str) -> Dict[str, int]:
    base = dict(FMS_BUDGETS)
    base.update(EQ_TRACK_BUDGETS.get(track, {}))
    return base


def patch_session_budgets(session: LabSession, track: str) -> None:
    """Persist track budgets into session JSON via notes + custom save fields."""
    # LabSession.save hardcodes FMS BUDGETS; callers write eq_track in notes.
    session.notes.append(f"eq_track={track} budgets={eq_budgets_for_track(track)}")


def gate_b_prime(
    *,
    base_hit_m7: float,
    cand_hit_m7: float,
    base_top20_y20: float,
    cand_top20_y20: float,
    mean_top20_pass_n: float = 20.0,
) -> bool:
    """T2 lab shortlist rule."""
    if mean_top20_pass_n < EQ_MARGINS["min_top20_pass_n"]:
        return False
    hit_improve = (base_hit_m7 - cand_hit_m7) >= EQ_MARGINS["min_hit_m7_improve_gate"]
    y20_ok = (cand_top20_y20 - base_top20_y20) >= -EQ_MARGINS[
        "max_top20_y20_worsen_gate"
    ]
    return bool(hit_improve and y20_ok)


__all__ = [
    "EQ_MARGINS",
    "EQ_TRACK_BUDGETS",
    "FOLD_SEAL",
    "FOLDS",
    "eq_budgets_for_track",
    "gate_b_prime",
    "patch_session_budgets",
]
