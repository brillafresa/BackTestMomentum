"""
Harness: run manifest + cumulative run registry (v1.18.0).

- ``write_manifest`` records run mode / requested & applied period / app version /
  fingerprints even when a run has no event snapshots.
- ``append_registry`` writes the header once and appends one row per run.
- Write failures are logged, never raised (the simulation must keep running).

How to run
----------
From repo root::

    python -m pytest tests/test_run_manifest.py -q
"""

from __future__ import annotations

import csv
import json

import pandas as pd

from src.engine.run_registry import (
    REGISTRY_COLUMNS,
    append_registry,
    build_manifest,
    write_manifest,
)
from src.logic.run_period import DataBounds, resolve_fixed_period
from src.metadata import APP_VERSION

BOUNDS = DataBounds(pd.Timestamp("2015-01-02"), pd.Timestamp("2026-08-25"), ("VOO",))


def test_manifest_has_mode_period_version_and_fingerprint(tmp_path):
    period = resolve_fixed_period("2021-03-06", n_days=10, bounds=BOUNDS)
    manifest = build_manifest(
        simulation_id="fixed_20261206_120000",
        run_id=1,
        run_meta={"run_mode": "fixed_date", "run_period": period.to_meta()},
        fms_meta={"production_fingerprint": "abc", "entry_gate_id": "gate_none"},
        master_list_size=42,
    )
    path = tmp_path / "snapshots" / "fixed_20261206_120000" / "run_1" / "run_manifest.json"
    assert write_manifest(str(path), manifest) is True
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["run_mode"] == "fixed_date"
    assert data["run_period"]["requested_start"] == "2021-03-06"
    assert data["run_period"]["applied_start"] == "2021-03-08"
    assert data["app_version"] == APP_VERSION
    assert data["production_fingerprint"] == "abc"
    assert data["entry_gate_id"] == "gate_none"
    assert data["master_list_size"] == 42
    assert data["created_at"]


def test_registry_header_written_once(tmp_path):
    path = tmp_path / "logs" / "run_registry.csv"
    row = {c: "" for c in REGISTRY_COLUMNS}
    row.update({"simulation_id": "s1", "run_id": 1, "run_mode": "random"})
    assert append_registry(str(path), row) is True
    row2 = dict(row, run_id=2, run_mode="fixed_date", unexpected="ignored")
    assert append_registry(str(path), row2) is True
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == REGISTRY_COLUMNS
    assert len(rows) == 3
    assert rows[2][REGISTRY_COLUMNS.index("run_mode")] == "fixed_date"


def test_write_failures_do_not_raise(tmp_path):
    blocker = tmp_path / "is_a_dir"
    blocker.mkdir()
    assert write_manifest(str(blocker), {"run_mode": "x"}) is False
    assert append_registry(str(blocker), {"run_mode": "x"}) is False
