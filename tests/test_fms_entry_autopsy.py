"""Harness: entry autopsy feature delta + soft prior mapping (no network)."""

from __future__ import annotations

import pandas as pd

from scripts.fms_entry_autopsy import compare_feature_means, soft_priors_from_delta


def test_compare_feature_means_orders_by_abs_delta():
    frame = pd.DataFrame(
        {
            "hard_within_30d": [True] * 6 + [False] * 6,
            "SEG_RET_0_5": [0.2] * 6 + [0.05] * 6,
            "R2_3M": [0.3] * 6 + [0.7] * 6,
        }
    )
    delta = compare_feature_means(frame, ["SEG_RET_0_5", "R2_3M"])
    assert list(delta["feature"]) == ["SEG_RET_0_5", "R2_3M"] or set(
        delta["feature"]
    ) == {"SEG_RET_0_5", "R2_3M"}
    row0 = delta.iloc[0]
    assert abs(row0["delta_hard_minus_surv"]) >= abs(
        delta.iloc[-1]["delta_hard_minus_surv"]
    )


def test_soft_priors_lean_down_when_hard_higher():
    delta = pd.DataFrame(
        [
            {
                "feature": "SEG_RET_0_5",
                "delta_hard_minus_surv": 0.1,
                "weight_hint": "w_recent",
            },
            {
                "feature": "R2_3M",
                "delta_hard_minus_surv": -0.2,
                "weight_hint": "w_grind",
            },
        ]
    )
    priors = soft_priors_from_delta(delta)
    assert "w_recent" in priors and "DOWN" in priors["w_recent"]
    assert "w_grind" in priors and "UP" in priors["w_grind"]
