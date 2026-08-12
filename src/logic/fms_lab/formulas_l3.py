"""L3 feature + formula hypotheses (lab-only).

Adds entry-survival features and ≤3 scorers. Does not mutate
PRODUCTION_ALIVE_PULLBACK_PARAMS / alive_pullback_v5.
"""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Sequence

import numpy as np
import pandas as pd

from src.logic.fms_features import (
    PRODUCTION_ALIVE_PULLBACK_PARAMS,
    _feature_col,
    softplus_series,
)

L3_TAIL_GUARD = "alive_pullback_l3_tail_guard"
L3_EXTENSION = "alive_pullback_l3_extension"
L3_CHOP = "alive_pullback_l3_chop"

L3_FORMULA_IDS: Sequence[str] = (L3_TAIL_GUARD, L3_EXTENSION, L3_CHOP)

# Columns required beyond PRODUCTION_FMS_COLUMNS for L3 scoring / cache.
L3_EXTRA_COLUMNS: Sequence[str] = (
    "DOWNSIDE_RMS_10D",
    "WORST_LOG_RETURN_20D",
    "EXT_FROM_HIGH_21",
    "NEG_DAY_FRAC_10D",
    "CHOP_RATIO",
    "Vol20_Ann",
    "R_3M",
)

# Documented default weights for new penalty terms (hypothesis constants).
L3_DEFAULT_WEIGHTS: Mapping[str, float] = {
    "w_downside_rms": 12.0,
    "w_worst_tail": 6.0,
    "w_ext_high": 10.0,
    "w_neg_frac": 8.0,
    "w_chop": 5.0,
}


def l3_params(base: Mapping[str, float] | None = None) -> Dict[str, float]:
    out = dict(base or PRODUCTION_ALIVE_PULLBACK_PARAMS)
    out.update(L3_DEFAULT_WEIGHTS)
    return out


def _alive_body_penalty(
    features: pd.DataFrame, params: Mapping[str, float]
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Shared alive_pullback body / base penalty / r3m gate (production skeleton)."""
    p = dict(params)
    recent = _feature_col(features, "SEG_RET_0_5")
    mid = _feature_col(features, "SEG_RET_5_21")
    prior = _feature_col(features, "SEG_RET_21_63")
    support = _feature_col(features, "PRIOR_SUPPORT_SIGN")
    r3m = _feature_col(features, "R_3M")
    r2 = _feature_col(features, "R2_3M", 0.5)
    breadth = _feature_col(features, "RECENT_UP_DAYS_5D") / 5.0
    dip_rec = _feature_col(features, "MID_DIP_RECOVERY")
    stale_run = _feature_col(features, "STALE_AFTER_RUN").clip(lower=0.0)
    jump_share = _feature_col(features, "RECENT_JUMP_SHARE_5D").clip(
        lower=0.0, upper=1.0
    )
    eff = _feature_col(features, "TREND_EFFICIENCY_REWARD_15D")

    recent_nl = np.sign(recent) * (np.abs(recent) ** p["pow_recent"])
    alive = softplus_series(recent) * support
    mid_term = p["w_mid_pos"] * softplus_series(mid) + p[
        "w_mid_neg_forgive"
    ] * dip_rec * (0.5 + support)
    grind = (
        softplus_series(r3m - p["floor"])
        * r2
        * (1.0 - jump_share)
        * softplus_series(eff + 0.05)
    )
    body = (
        p["w_recent"] * recent_nl
        + p["alive_boost"] * alive
        + mid_term
        + p["w_prior"] * prior * (0.5 + support)
        + p["w_abs"] * softplus_series(r3m - p["floor"])
        + p["w_breadth"] * breadth
        + p["w_grind"] * grind
        + p["w_eff"] * softplus_series(eff)
    )
    penalty = (
        1.0
        + p["w_stale_run"] * stale_run
        + p["w_jump_share"] * softplus_series(jump_share - 0.55)
    )
    gate = softplus_series(r3m - p["floor"] * 0.5)
    return body, penalty, gate


def score_l3_tail_guard(
    features: pd.DataFrame,
    params: Mapping[str, float] | None = None,
) -> pd.Series:
    """H1: penalize downside RMS and worst single-day log loss."""
    p = l3_params(params)
    body, penalty, gate = _alive_body_penalty(features, p)
    downside = _feature_col(features, "DOWNSIDE_RMS_10D").clip(lower=0.0)
    worst = _feature_col(features, "WORST_LOG_RETURN_20D")
    # worst is negative; softplus(-worst) grows with crash severity
    penalty = (
        penalty
        + p["w_downside_rms"] * softplus_series(downside * 20.0)
        + p["w_worst_tail"] * softplus_series((-worst).clip(lower=0.0) * 10.0)
    )
    return (gate * body / penalty).astype(float).rename("FMS")


def score_l3_extension(
    features: pd.DataFrame,
    params: Mapping[str, float] | None = None,
) -> pd.Series:
    """H2: penalize extension from 21d high and recent down-day fraction."""
    p = l3_params(params)
    body, penalty, gate = _alive_body_penalty(features, p)
    ext = _feature_col(features, "EXT_FROM_HIGH_21").clip(lower=0.0)
    neg_frac = _feature_col(features, "NEG_DAY_FRAC_10D").clip(lower=0.0, upper=1.0)
    penalty = (
        penalty
        + p["w_ext_high"] * softplus_series(ext * 5.0)
        + p["w_neg_frac"] * softplus_series(neg_frac - 0.4)
    )
    return (gate * body / penalty).astype(float).rename("FMS")


def score_l3_chop(
    features: pd.DataFrame,
    params: Mapping[str, float] | None = None,
) -> pd.Series:
    """H3: penalize high realized vol relative to |R_3M| (chop)."""
    p = l3_params(params)
    body, penalty, gate = _alive_body_penalty(features, p)
    chop = _feature_col(features, "CHOP_RATIO").clip(lower=0.0)
    penalty = penalty + p["w_chop"] * softplus_series(chop - 1.0)
    return (gate * body / penalty).astype(float).rename("FMS")


L3_SCORERS: Dict[str, Callable[..., pd.Series]] = {
    L3_TAIL_GUARD: score_l3_tail_guard,
    L3_EXTENSION: score_l3_extension,
    L3_CHOP: score_l3_chop,
}


def score_l3(
    formula_id: str,
    features: pd.DataFrame,
    params: Mapping[str, float] | None = None,
) -> pd.Series:
    if formula_id not in L3_SCORERS:
        raise KeyError(f"Unknown L3 formula_id={formula_id}")
    return L3_SCORERS[formula_id](features, params)
