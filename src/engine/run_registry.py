"""
Run manifest + cumulative run registry (v1.18.0).

- ``run_manifest.json`` (per run, written before the loop starts) keeps run mode,
  requested / applied period, app version and fingerprints even when a run
  produces no event snapshots.
- ``logs/run_registry.csv`` appends one row per finished run (random and fixed),
  so random and fixed-date results can be compared (A/B) across sessions.

Write failures are logged and reported via the return value; they never raise.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.metadata import APP_VERSION

logger = logging.getLogger(__name__)

MANIFEST_NAME = "run_manifest.json"
REGISTRY_NAME = "run_registry.csv"

REGISTRY_COLUMNS: List[str] = [
    "simulation_id",
    "run_id",
    "run_mode",
    "requested_start",
    "requested_end",
    "requested_days",
    "applied_start",
    "applied_end",
    "decision_days",
    "final_equity",
    "total_return",
    "voo_return",
    "cagr",
    "mdd",
    "app_version",
    "entry_gate_id",
    "finished_at",
]


def build_manifest(
    simulation_id: str,
    run_id: int,
    run_meta: Dict[str, Any],
    fms_meta: Optional[Dict[str, Any]] = None,
    master_list_size: Optional[int] = None,
) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {
        "simulation_id": simulation_id,
        "run_id": run_id,
        "run_mode": run_meta.get("run_mode"),
        "run_period": run_meta.get("run_period"),
        "master_list_size": master_list_size,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    manifest.update(fms_meta or {})
    manifest["app_version"] = APP_VERSION
    return manifest


def write_manifest(path: str, manifest: Dict[str, Any]) -> bool:
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2, default=str)
        return True
    except Exception as e:
        logger.error("Failed to write run manifest %s: %s", path, e)
        return False


def append_registry(path: str, row: Dict[str, Any]) -> bool:
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        new_file = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=REGISTRY_COLUMNS, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerow({c: row.get(c, "") for c in REGISTRY_COLUMNS})
        return True
    except Exception as e:
        logger.error("Failed to append run registry %s: %s", path, e)
        return False
