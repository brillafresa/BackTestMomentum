"""Rearm policy identifiers and frozen knobs for Stage 1.

All policies keep the champion trail geometry: arm +10% vs the policy's
activation anchor, trigger ``Low <= HWM * 0.93``, sell 40%. Arming always
reads ``prior_3d_median``, never HWM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

POLICY_IDS: Tuple[str, ...] = ("B0", "T1", "T2", "T3", "T4", "T5a", "T5b")
COST_BASES: Tuple[str, ...] = ("FIFO", "AVG_COST")

TRAIL_ACTIVATION_MULT = 1.10
TRAIL_TRIGGER_MULT = 0.93
T4_BLOCK_DAYS = 20
T5_MAX_FILLS = 2


@dataclass(frozen=True)
class PolicySpec:
    policy_id: str
    lock_after_first_partial: bool = False
    breakout_prev_hwm: bool = False
    trail_price_anchor: bool = False
    cooldown_days: int = 0
    max_trail_fills: int = 0  # 0 = unlimited


POLICIES: Dict[str, PolicySpec] = {
    "B0": PolicySpec("B0"),
    "T1": PolicySpec("T1", lock_after_first_partial=True),
    "T2": PolicySpec("T2", breakout_prev_hwm=True),
    "T3": PolicySpec("T3", trail_price_anchor=True),
    "T4": PolicySpec("T4", cooldown_days=T4_BLOCK_DAYS),
    "T5a": PolicySpec("T5a", breakout_prev_hwm=True, max_trail_fills=T5_MAX_FILLS),
    "T5b": PolicySpec("T5b", trail_price_anchor=True, max_trail_fills=T5_MAX_FILLS),
}


def resolve_policy(policy_id: str) -> PolicySpec:
    key = str(policy_id).strip()
    if key not in POLICIES:
        raise ValueError(f"policy must be one of {POLICY_IDS}, got {policy_id!r}")
    return POLICIES[key]
