"""Entry survival gate (Score B) — lab / injectable; default off.

Keeps PRODUCTION FMS as Score A for Top20 ranking. Pure functions for harness.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

GATE_NONE = "gate_none"

GATE_TAIL = "gate_tail"
GATE_EXTENSION = "gate_extension"
GATE_CHOP = "gate_chop"
GATE_TAIL_AND_EXT = "gate_tail_and_ext"
GATE_SOFT_SCORE = "gate_soft_score"
GATE_HIT_PROXY = "gate_hit_proxy"
GATE_VOL_CAP = "gate_vol_cap"
GATE_STALE_JUMP = "gate_stale_jump"

# Production Score B off (v1.16.0). Lab may still inject GATE_VOL_CAP.
# Historical EQ T2 winner (eq_t2_gate / Gate C holdout 2022H2) kept as lab option.
PRODUCTION_ENTRY_GATE_ID = GATE_NONE
PRODUCTION_ENTRY_GATE_PARAMS: Dict[str, float] = {}
PRODUCTION_ENTRY_GATE_SESSION = "eq_t2_gate"
PRODUCTION_ENTRY_GATE_FINGERPRINT = "af0b1b0724d25e40"  # gate_none|[]

T2_GATE_ORDER: Sequence[str] = (
    GATE_TAIL,
    GATE_EXTENSION,
    GATE_CHOP,
    GATE_TAIL_AND_EXT,
    GATE_SOFT_SCORE,
    GATE_HIT_PROXY,
    GATE_VOL_CAP,
    GATE_STALE_JUMP,
)

# Documented default thresholds (τ grids may override soft/hit).
DEFAULT_GATE_PARAMS: Dict[str, Dict[str, float]] = {
    GATE_TAIL: {"max_downside_rms": 0.025, "max_worst_log_loss": 0.06},
    GATE_EXTENSION: {"max_ext_high": 0.12, "max_neg_frac": 0.65},
    GATE_CHOP: {"max_chop": 2.5},
    GATE_TAIL_AND_EXT: {
        "max_downside_rms": 0.025,
        "max_worst_log_loss": 0.06,
        "max_ext_high": 0.12,
        "max_neg_frac": 0.65,
    },
    GATE_SOFT_SCORE: {"max_risk": 1.0},
    GATE_HIT_PROXY: {"max_risk": 1.2},
    GATE_VOL_CAP: {"max_vol20": 0.85},
    GATE_STALE_JUMP: {"max_stale_run": 0.05, "max_jump_share": 0.75},
}

# Feature columns inspected by each entry gate (used by CachedFmsProvider replay checks).
_ALL_RISK_COLUMNS: Tuple[str, ...] = (
    "DOWNSIDE_RMS_10D",
    "WORST_LOG_RETURN_20D",
    "EXT_FROM_HIGH_21",
    "NEG_DAY_FRAC_10D",
    "CHOP_RATIO",
    "Vol20_Ann",
    "STALE_AFTER_RUN",
    "RECENT_JUMP_SHARE_5D",
)

GATE_REQUIRED_COLUMNS: Dict[str, Tuple[str, ...]] = {
    GATE_NONE: (),
    GATE_TAIL: ("DOWNSIDE_RMS_10D", "WORST_LOG_RETURN_20D"),
    GATE_EXTENSION: ("EXT_FROM_HIGH_21", "NEG_DAY_FRAC_10D"),
    GATE_CHOP: ("CHOP_RATIO",),
    GATE_TAIL_AND_EXT: (
        "DOWNSIDE_RMS_10D",
        "WORST_LOG_RETURN_20D",
        "EXT_FROM_HIGH_21",
        "NEG_DAY_FRAC_10D",
    ),
    GATE_SOFT_SCORE: _ALL_RISK_COLUMNS,
    GATE_HIT_PROXY: _ALL_RISK_COLUMNS,
    GATE_VOL_CAP: ("Vol20_Ann",),
    GATE_STALE_JUMP: ("STALE_AFTER_RUN", "RECENT_JUMP_SHARE_5D"),
}


@dataclass
class EntryGateConfig:
    gate_id: str = GATE_NONE
    params: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def production(cls) -> "EntryGateConfig":
        return cls(
            gate_id=PRODUCTION_ENTRY_GATE_ID,
            params=dict(PRODUCTION_ENTRY_GATE_PARAMS),
        )

    def fingerprint(self) -> str:
        items = sorted((str(k), float(v)) for k, v in self.params.items())
        payload = "|".join([self.gate_id, json.dumps(items, separators=(",", ":"))])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_meta(self) -> Dict[str, Any]:
        return {
            "entry_gate_id": self.gate_id,
            "entry_gate_params": dict(self.params),
            "entry_gate_fingerprint": self.fingerprint(),
            "entry_gate_active": self.gate_id != GATE_NONE,
            "entry_gate_is_production": (
                self.gate_id == PRODUCTION_ENTRY_GATE_ID
                and dict(self.params) == dict(PRODUCTION_ENTRY_GATE_PARAMS)
            ),
        }


def resolve_gate_params(
    gate_id: str, overrides: Optional[Mapping[str, float]] = None
) -> Dict[str, float]:
    base = dict(DEFAULT_GATE_PARAMS.get(gate_id, {}))
    if overrides:
        base.update({k: float(v) for k, v in overrides.items()})
    return base


def _col(row: Mapping[str, Any], name: str, default: float = 0.0) -> float:
    if name not in row:
        return default
    try:
        v = float(row[name])
    except (TypeError, ValueError):
        return default
    if not np.isfinite(v):
        return default
    return v


def linear_risk_score(row: Mapping[str, Any]) -> float:
    """Unitless risk; higher = worse entry survival (lab Score B)."""
    downside = _col(row, "DOWNSIDE_RMS_10D")
    worst = abs(min(_col(row, "WORST_LOG_RETURN_20D"), 0.0))
    ext = max(_col(row, "EXT_FROM_HIGH_21"), 0.0)
    neg = _col(row, "NEG_DAY_FRAC_10D")
    chop = max(_col(row, "CHOP_RATIO"), 0.0)
    vol = max(_col(row, "Vol20_Ann"), 0.0)
    stale = max(_col(row, "STALE_AFTER_RUN"), 0.0)
    jump = _col(row, "RECENT_JUMP_SHARE_5D")
    return float(
        40.0 * downside
        + 15.0 * worst
        + 8.0 * ext
        + 1.5 * max(neg - 0.4, 0.0)
        + 0.4 * max(chop - 1.0, 0.0)
        + 0.8 * max(vol - 0.4, 0.0)
        + 20.0 * stale
        + 1.2 * max(jump - 0.55, 0.0)
    )


def passes_entry_gate(
    row: Mapping[str, Any],
    gate_id: str,
    params: Optional[Mapping[str, float]] = None,
) -> bool:
    """Return True if ticker may be newly admitted (after Top20)."""
    if gate_id in (GATE_NONE, "", None):
        return True
    p = resolve_gate_params(gate_id, params)

    if gate_id == GATE_TAIL:
        return (
            _col(row, "DOWNSIDE_RMS_10D") <= p["max_downside_rms"]
            and abs(min(_col(row, "WORST_LOG_RETURN_20D"), 0.0))
            <= p["max_worst_log_loss"]
        )
    if gate_id == GATE_EXTENSION:
        return (
            _col(row, "EXT_FROM_HIGH_21") <= p["max_ext_high"]
            and _col(row, "NEG_DAY_FRAC_10D") <= p["max_neg_frac"]
        )
    if gate_id == GATE_CHOP:
        return _col(row, "CHOP_RATIO") <= p["max_chop"]
    if gate_id == GATE_TAIL_AND_EXT:
        return passes_entry_gate(row, GATE_TAIL, p) and passes_entry_gate(
            row, GATE_EXTENSION, p
        )
    if gate_id in (GATE_SOFT_SCORE, GATE_HIT_PROXY):
        return linear_risk_score(row) <= p["max_risk"]
    if gate_id == GATE_VOL_CAP:
        return _col(row, "Vol20_Ann") <= p["max_vol20"]
    if gate_id == GATE_STALE_JUMP:
        return (
            _col(row, "STALE_AFTER_RUN") <= p["max_stale_run"]
            and _col(row, "RECENT_JUMP_SHARE_5D") <= p["max_jump_share"]
        )
    raise KeyError(f"Unknown entry gate_id={gate_id}")


def apply_gate_mask(
    frame: pd.DataFrame,
    gate_id: str,
    params: Optional[Mapping[str, float]] = None,
) -> pd.Series:
    """Boolean Series indexed like ``frame`` (True = pass)."""
    if frame.empty:
        return pd.Series(dtype=bool)
    flags = []
    for idx, row in frame.iterrows():
        flags.append(passes_entry_gate(row.to_dict(), gate_id, params))
    return pd.Series(flags, index=frame.index, dtype=bool)
