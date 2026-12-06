"""
Harness: Momentum policy source integrity (v1.17.0).

``policy_data/SOURCE.json`` pins the Momentum commit and the sha256 of every file
copied from it. Any local edit to a mirrored file fails this test, so BackTest
cannot silently diverge from Momentum. Re-sync from Momentum, then update the manifest.

How to run
----------
From repo root::

    python -m pytest tests/test_policy_source_integrity.py -q
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "policy_data" / "SOURCE.json"
MOMENTUM_COMMIT = "228710fa5ff33dee86d5d2d6b7e95c310d9bd930"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest() -> dict:
    assert MANIFEST.exists(), "policy_data/SOURCE.json is missing (run the Momentum sync)"
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_pins_momentum_v521_commit():
    data = _manifest()
    assert data["momentum_version"] == "v5.2.1"
    assert data["momentum_commit"] == MOMENTUM_COMMIT


def test_manifest_lists_required_policy_files():
    files = _manifest()["files"]
    required = {
        "src/logic/universe_policy.py",
        "policy_data/krx_etf_tracking_multiple.csv",
        "universe/korean_universe.csv",
        "universe/hongkong_universe.csv",
    }
    assert required <= set(files)


@pytest.mark.parametrize(
    "rel",
    [
        "src/logic/universe_policy.py",
        "policy_data/krx_etf_tracking_multiple.csv",
        "universe/korean_universe.csv",
        "universe/hongkong_universe.csv",
    ],
)
def test_mirrored_file_matches_manifest_sha256(rel):
    expected = _manifest()["files"][rel]["sha256"]
    path = REPO_ROOT / rel
    assert path.exists(), f"missing mirrored file: {rel}"
    assert _sha256(path) == expected, f"{rel} differs from Momentum {MOMENTUM_COMMIT[:7]}"
