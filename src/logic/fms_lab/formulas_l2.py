"""L2 formula hypotheses (same features, structural changes). Lab-only.

Does not modify PRODUCTION_ALIVE_PULLBACK_PARAMS / alive_pullback_v5.
Max 3 formulas per Gate D protocol.
"""

from __future__ import annotations

from typing import Callable, Dict, Mapping

import numpy as np
import pandas as pd

from src.logic.fms_features import (
    PRODUCTION_ALIVE_PULLBACK_PARAMS,
    _feature_col,
    softplus_series,
)

# Hypothesis IDs (≤3)
L2_MID_DAMP = "alive_pullback_l2_mid_damp"
L2_GRIND_DOWNSIDE = "alive_pullback_l2_grind_downside"
L2_DECOUPLE_ALIVE = "alive_pullback_l2_decouple_alive"

L2_FORMULA_IDS = (L2_MID_DAMP, L2_GRIND_DOWNSIDE, L2_DECOUPLE_ALIVE)


def _base_parts(features: pd.DataFrame, params: Mapping[str, float]):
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
    return p, recent, mid, prior, support, r3m, r2, breadth, dip_rec, stale_run, jump_share, eff


def score_l2_mid_damp(
    features: pd.DataFrame,
    params: Mapping[str, float] | None = None,
) -> pd.Series:
    """H1: damp mid softplus so w_mid_pos cannot dominate body."""
    p = dict(params or PRODUCTION_ALIVE_PULLBACK_PARAMS)
    (
        _,
        recent,
        mid,
        prior,
        support,
        r3m,
        r2,
        breadth,
        dip_rec,
        stale_run,
        jump_share,
        eff,
    ) = _base_parts(features, p)

    recent_nl = np.sign(recent) * (np.abs(recent) ** p["pow_recent"])
    alive = softplus_series(recent) * support
    mid_sp = softplus_series(mid)
    # Saturating mid: w_mid_pos * mid_sp / (1 + k * mid_sp)
    mid_term = p["w_mid_pos"] * mid_sp / (1.0 + 8.0 * mid_sp) + p[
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
    score = softplus_series(r3m - p["floor"] * 0.5) * body / penalty
    return score.astype(float).rename("FMS")


def score_l2_grind_downside(
    features: pd.DataFrame,
    params: Mapping[str, float] | None = None,
) -> pd.Series:
    """H2: stronger penalty when recent weakness co-occurs with jump/stale."""
    p = dict(params or PRODUCTION_ALIVE_PULLBACK_PARAMS)
    (
        _,
        recent,
        mid,
        prior,
        support,
        r3m,
        r2,
        breadth,
        dip_rec,
        stale_run,
        jump_share,
        eff,
    ) = _base_parts(features, p)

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
    # Extra: grind suppressed when recent negative
    grind = grind / (1.0 + 4.0 * softplus_series((-recent).clip(lower=0.0)))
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
    downside = softplus_series((-recent).clip(lower=0.0)) * (
        0.5 + jump_share + stale_run.clip(upper=1.0)
    )
    penalty = (
        1.0
        + p["w_stale_run"] * stale_run
        + p["w_jump_share"] * softplus_series(jump_share - 0.55)
        + 3.0 * downside
    )
    score = softplus_series(r3m - p["floor"] * 0.5) * body / penalty
    return score.astype(float).rename("FMS")


def score_l2_decouple_alive(
    features: pd.DataFrame,
    params: Mapping[str, float] | None = None,
) -> pd.Series:
    """H3: remove softplus(recent)*support alive boost; credit prior-supported trend instead."""
    p = dict(params or PRODUCTION_ALIVE_PULLBACK_PARAMS)
    (
        _,
        recent,
        mid,
        prior,
        support,
        r3m,
        r2,
        breadth,
        dip_rec,
        stale_run,
        jump_share,
        eff,
    ) = _base_parts(features, p)

    recent_nl = np.sign(recent) * (np.abs(recent) ** p["pow_recent"])
    # Decoupled: alive credit needs prior support + 3m floor, not recent softplus
    alive_gate = (
        p["alive_boost"]
        * support
        * softplus_series(prior)
        * softplus_series(r3m - p["floor"])
    )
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
        + alive_gate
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
    score = softplus_series(r3m - p["floor"] * 0.5) * body / penalty
    return score.astype(float).rename("FMS")


L2_SCORERS: Dict[str, Callable[..., pd.Series]] = {
    L2_MID_DAMP: score_l2_mid_damp,
    L2_GRIND_DOWNSIDE: score_l2_grind_downside,
    L2_DECOUPLE_ALIVE: score_l2_decouple_alive,
}


def score_l2(
    formula_id: str,
    features: pd.DataFrame,
    params: Mapping[str, float] | None = None,
) -> pd.Series:
    if formula_id not in L2_SCORERS:
        raise KeyError(f"Unknown L2 formula_id={formula_id}")
    return L2_SCORERS[formula_id](features, params)
