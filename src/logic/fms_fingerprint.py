"""FMS scorer / production fingerprints (no network).

Used by backtester snapshots, lab sessions, purge, and handoff manifests.
Tradeability version bumps when OHLC disqualification thresholds change.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping, Optional

from src.logic.fms_features import (
    PRODUCTION_ALIVE_PULLBACK_PARAMS,
    PRODUCTION_FORMULA_ID,
    PRODUCTION_SESSION_ID,
)
from src.metadata import APP_VERSION

# Bump when tradeability thresholds / denominator / schema (Tradeable split) change.
TRADEABILITY_VERSION = "tr_v4_tradeable_tr30_med3_dd07x4"


def _canonical_params(params: Mapping[str, float]) -> str:
    items = sorted((str(k), float(v)) for k, v in params.items())
    return json.dumps(items, separators=(",", ":"), ensure_ascii=True)


def fingerprint_params(
    formula_id: str,
    params: Mapping[str, float],
    tradeability_version: str = TRADEABILITY_VERSION,
) -> str:
    """Stable short hash for a scorer configuration."""
    payload = "|".join(
        [formula_id, tradeability_version, _canonical_params(params)]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def production_fingerprint() -> str:
    return fingerprint_params(
        PRODUCTION_FORMULA_ID, PRODUCTION_ALIVE_PULLBACK_PARAMS
    )


def scorer_fingerprint(
    params: Optional[Mapping[str, float]] = None,
    formula_id: str = PRODUCTION_FORMULA_ID,
) -> str:
    p = PRODUCTION_ALIVE_PULLBACK_PARAMS if params is None else params
    return fingerprint_params(formula_id, p)


def fingerprint_metadata(
    params: Optional[Mapping[str, float]] = None,
    *,
    fms_session_id: Optional[str] = None,
    formula_id: str = PRODUCTION_FORMULA_ID,
) -> Dict[str, Any]:
    """Fields to embed in snapshots / simulation_state / lab reports."""
    prod_fp = production_fingerprint()
    score_fp = scorer_fingerprint(params, formula_id=formula_id)
    return {
        "app_version": APP_VERSION,
        "fms_formula_id": formula_id,
        "fms_session_id": fms_session_id or PRODUCTION_SESSION_ID,
        "production_fingerprint": prod_fp,
        "scorer_fingerprint": score_fp,
        "tradeability_version": TRADEABILITY_VERSION,
        "scorer_is_production": score_fp == prod_fp,
    }
