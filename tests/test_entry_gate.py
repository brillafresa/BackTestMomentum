"""
Harness: entry-gate pure functions + production default (isolation).

Purpose
-------
- ``gate_none`` always admits.
- Lab gates (tail / soft score / ``gate_vol_cap``) still enforce thresholds.
- Production ``EntryGateConfig.production()`` is ``gate_none`` (v1.16.0).

How to run
----------
From repo root (no network / no DataFetcher)::

    python -m pytest tests/test_entry_gate.py -q
"""

from __future__ import annotations

import pandas as pd

from src.logic.entry_gate import (
    GATE_NONE,
    GATE_SOFT_SCORE,
    GATE_TAIL,
    GATE_VOL_CAP,
    PRODUCTION_ENTRY_GATE_FINGERPRINT,
    EntryGateConfig,
    apply_gate_mask,
    linear_risk_score,
    passes_entry_gate,
)


def test_gate_none_always_passes() -> None:
    assert passes_entry_gate({"DOWNSIDE_RMS_10D": 1.0}, GATE_NONE)


def test_gate_tail_threshold() -> None:
    good = {"DOWNSIDE_RMS_10D": 0.01, "WORST_LOG_RETURN_20D": -0.02}
    bad = {"DOWNSIDE_RMS_10D": 0.05, "WORST_LOG_RETURN_20D": -0.02}
    assert passes_entry_gate(good, GATE_TAIL)
    assert not passes_entry_gate(bad, GATE_TAIL)


def test_soft_score_and_mask() -> None:
    rows = pd.DataFrame(
        [
            {
                "DOWNSIDE_RMS_10D": 0.01,
                "WORST_LOG_RETURN_20D": -0.01,
                "EXT_FROM_HIGH_21": 0.02,
                "NEG_DAY_FRAC_10D": 0.3,
                "CHOP_RATIO": 1.0,
                "Vol20_Ann": 0.3,
                "STALE_AFTER_RUN": 0.0,
                "RECENT_JUMP_SHARE_5D": 0.4,
            },
            {
                "DOWNSIDE_RMS_10D": 0.08,
                "WORST_LOG_RETURN_20D": -0.1,
                "EXT_FROM_HIGH_21": 0.2,
                "NEG_DAY_FRAC_10D": 0.8,
                "CHOP_RATIO": 5.0,
                "Vol20_Ann": 1.2,
                "STALE_AFTER_RUN": 0.2,
                "RECENT_JUMP_SHARE_5D": 0.9,
            },
        ],
        index=["SAFE", "RISKY"],
    )
    assert linear_risk_score(rows.loc["SAFE"]) < linear_risk_score(rows.loc["RISKY"])
    mask = apply_gate_mask(rows, GATE_SOFT_SCORE, {"max_risk": 1.5})
    assert bool(mask.loc["SAFE"]) is True
    assert bool(mask.loc["RISKY"]) is False


def test_production_entry_gate_is_gate_none() -> None:
    cfg = EntryGateConfig.production()
    assert cfg.gate_id == GATE_NONE
    assert cfg.params == {}
    assert cfg.to_meta()["entry_gate_is_production"] is True
    assert cfg.to_meta()["entry_gate_active"] is False
    assert cfg.fingerprint() == PRODUCTION_ENTRY_GATE_FINGERPRINT


def test_lab_vol_cap_still_blocks_high_vol() -> None:
    # Lab/experimental gate remains available; production no longer uses it.
    assert passes_entry_gate({}, GATE_VOL_CAP, {"max_vol20": 0.45})
    assert not passes_entry_gate(
        {"Vol20_Ann": 0.9}, GATE_VOL_CAP, {"max_vol20": 0.45}
    )
