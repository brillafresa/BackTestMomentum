"""
Read-only loaders for the Momentum policy snapshots (v1.17.0).

Mirrors Momentum ``universe_utils`` (``load_krx_tracking_labels``,
``load_us_leveraged_inverse_denylist``): same function names, same relative
paths under ``policy_data/``, same fail-open behaviour (missing or unreadable
file -> empty value). No network access.

The pure judgement lives in ``src/logic/universe_policy.py`` (byte-identical to
Momentum). Do not add BackTest-only tickers here; policy changes go to Momentum first.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, FrozenSet, Optional

import pandas as pd

POLICY_DATA_DIR = "policy_data"
KRX_TRACKING_SNAPSHOT_PATH = os.path.join(POLICY_DATA_DIR, "krx_etf_tracking_multiple.csv")
US_LEVERAGED_INVERSE_SNAPSHOT_PATH = os.path.join(POLICY_DATA_DIR, "us_leveraged_inverse_etfs.csv")

# Same column name as Momentum ``core.krx_universe.TRACKING_LABEL_COL``.
TRACKING_LABEL_COL = "TrackingLabel"

# Default paths resolve from the repository root, not the process cwd, so a run
# started from another directory cannot silently disable the policy (fail-open).
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_path(relative: str) -> str:
    return str(_REPO_ROOT / relative)


def load_krx_tracking_labels(path: Optional[str] = None) -> Dict[str, str]:
    """Load ``{Symbol: TrackingLabel}`` from the KRX snapshot ({} if missing/unreadable)."""
    path = _default_path(KRX_TRACKING_SNAPSHOT_PATH) if path is None else path
    try:
        if not os.path.exists(path):
            return {}
        snap = pd.read_csv(path, dtype=str)
        if "Symbol" not in snap.columns or TRACKING_LABEL_COL not in snap.columns:
            return {}
        return dict(zip(snap["Symbol"].astype(str), snap[TRACKING_LABEL_COL].astype(str)))
    except Exception:
        return {}


def load_us_leveraged_inverse_denylist(path: Optional[str] = None) -> FrozenSet[str]:
    """Load the optional US L&I snapshot (empty set if missing). Not shipped with Momentum v5.2.1."""
    path = _default_path(US_LEVERAGED_INVERSE_SNAPSHOT_PATH) if path is None else path
    try:
        if not os.path.exists(path):
            return frozenset()
        snap = pd.read_csv(path, dtype=str)
        if "Symbol" not in snap.columns:
            return frozenset()
        return frozenset(
            s.strip().upper() for s in snap["Symbol"].dropna().astype(str) if s.strip()
        )
    except Exception:
        return frozenset()
