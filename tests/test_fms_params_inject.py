"""Params injection into FMS scoring (harness, no network)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from src.logic.analysis import FMSCalculator
from src.logic.fms_features import (
    PRODUCTION_ALIVE_PULLBACK_PARAMS,
    build_panel_feature_frame,
    score_alive_pullback_from_params,
    score_production_fms_features,
)
from src.logic.fms_fingerprint import production_fingerprint, scorer_fingerprint


def test_injected_params_change_score() -> None:
    feat = pd.DataFrame(
        {
            "SEG_RET_0_5": [0.02],
            "SEG_RET_5_21": [-0.01],
            "SEG_RET_21_63": [0.08],
            "PRIOR_SUPPORT_SIGN": [1.0],
            "R_3M": [0.10],
            "R2_3M": [0.85],
            "RECENT_UP_DAYS_5D": [4.0],
            "MID_DIP_RECOVERY": [0.0002],
            "STALE_AFTER_RUN": [0.0],
            "RECENT_JUMP_SHARE_5D": [0.25],
            "TREND_EFFICIENCY_REWARD_15D": [0.4],
        },
        index=["SYN"],
    )
    base = float(
        score_production_fms_features(feat).iloc[0]
    )
    tweaked = copy.deepcopy(dict(PRODUCTION_ALIVE_PULLBACK_PARAMS))
    tweaked["w_recent"] = tweaked["w_recent"] * 3.0
    alt = float(score_production_fms_features(feat, params=tweaked).iloc[0])
    assert alt != base
    # PRODUCTION constant unchanged
    assert PRODUCTION_ALIVE_PULLBACK_PARAMS["w_recent"] != tweaked["w_recent"]


def test_calculate_fms_params_kwarg() -> None:
    idx = pd.date_range("2024-01-01", periods=80, freq="B")
    close = 100.0 * np.exp(np.cumsum(np.full(80, 0.002)))
    df = pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Adj Close": close,
            "Volume": np.full(80, 1_000_000.0),
        },
        index=idx,
    )
    base = FMSCalculator.calculate_fms({"AAA": df})
    tweaked = copy.deepcopy(dict(PRODUCTION_ALIVE_PULLBACK_PARAMS))
    tweaked["alive_boost"] = tweaked["alive_boost"] * 2.5
    alt = FMSCalculator.calculate_fms({"AAA": df}, params=tweaked)
    assert float(base.loc["AAA", "FMS"]) != float(alt.loc["AAA", "FMS"])


def test_scorer_fingerprint_differs_when_params_change() -> None:
    fp0 = production_fingerprint()
    tweaked = copy.deepcopy(dict(PRODUCTION_ALIVE_PULLBACK_PARAMS))
    tweaked["w_grind"] *= 1.1
    assert scorer_fingerprint(tweaked) != fp0
    assert scorer_fingerprint(None) == fp0
