#!/usr/bin/env python
"""
Read-only check: BackTest policy mirror vs Momentum (v1.17.0).

Compares, against the Momentum commit pinned in ``policy_data/SOURCE.json``:
  - mirrored file bytes (sha256; CSVs compared after CRLF -> LF normalisation)
  - local BackTest files vs manifest (local edits)
  - exit cut (Momentum ``FMS_ACTION_CUT_EXIT`` vs BackTest ``StrategyEngine.FMS_CUT_EXIT``)
  - budget FMS thresholds (Momentum ``FMS_ACTION_CUT_300K/200K`` vs BackTest
    ``FMS_CUT_ACCUM_HIGH/MID``). Thresholds only: the daily KRW amounts are a
    BackTest experiment (v1.19.0 inverse tiers) and are intentionally not compared.
  - curated US L&I list (Momentum ``CURATED_US_LEVERAGED_INVERSE`` vs BackTest)

Momentum is read via ``git show <commit>:<path>`` and parsed with ``ast`` (never
imported or executed). It never writes files.

Exit codes: 0 in sync, 1 mismatch found, 2 Momentum repo / commit unavailable.

Usage (from repo root)::

    python scripts/check_momentum_sync.py                 # default ../Momentum
    python scripts/check_momentum_sync.py --momentum D:\\path\\Momentum
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Set

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "policy_data" / "SOURCE.json"
CSV_SUFFIXES = (".csv",)

sys.path.insert(0, str(REPO_ROOT))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalise(rel: str, data: bytes) -> bytes:
    if rel.endswith(CSV_SUFFIXES):
        return data.replace(b"\r\n", b"\n")
    return data


def _git_show(momentum: Path, commit: str, rel: str) -> Optional[bytes]:
    proc = subprocess.run(
        ["git", "-C", str(momentum), "show", f"{commit}:{rel}"],
        capture_output=True,
    )
    return proc.stdout if proc.returncode == 0 else None


def _git_dirty(momentum: Path, rels: List[str]) -> List[str]:
    proc = subprocess.run(
        ["git", "-C", str(momentum), "status", "--porcelain", "--", *rels],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return [line for line in proc.stdout.splitlines() if line.strip()]


def _curated_from_source(src: str) -> Set[str]:
    """Extract string literals from ``CURATED_US_LEVERAGED_INVERSE = frozenset({...})`` via ast."""
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "CURATED_US_LEVERAGED_INVERSE" for t in targets):
                return {
                    n.value.strip().upper()
                    for n in ast.walk(node.value)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                }
    return set()


def _int_or_float_const(src: str, name: str) -> Optional[float]:
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                return float(node.value.value)
    return None


def _backtest_curated() -> Set[str]:
    from src.logic.universe_policy import CURATED_US_LEVERAGED_INVERSE

    return {str(s).strip().upper() for s in CURATED_US_LEVERAGED_INVERSE}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--momentum",
        default=str(REPO_ROOT.parent / "Momentum"),
        help="path to the Momentum repository (default: sibling folder ../Momentum)",
    )
    args = parser.parse_args(argv)
    momentum = Path(args.momentum).resolve()

    if not MANIFEST.exists():
        print("FAIL: policy_data/SOURCE.json missing")
        return 1
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    commit: str = manifest["momentum_commit"]
    problems: List[str] = []
    warnings: List[str] = []

    if not (momentum / ".git").exists():
        print(f"ERROR: not a git repository: {momentum}")
        return 2
    probe = _git_show(momentum, commit, "config.py")
    if probe is None:
        print(f"ERROR: commit {commit[:7]} not found in {momentum}")
        return 2

    print(f"Momentum: {momentum}")
    print(f"Pinned:   {manifest['momentum_version']} {commit[:7]}")
    print("-" * 60)

    # 1. Mirrored files: local bytes vs manifest, and Momentum commit vs manifest.
    rels = list(manifest["files"].keys())
    for rel, meta in manifest["files"].items():
        expected = meta["sha256"]
        local_path = REPO_ROOT / rel
        if not local_path.exists():
            problems.append(f"missing local file: {rel}")
            continue
        local_sha = _sha256(local_path.read_bytes())
        if local_sha != expected:
            problems.append(f"local edit detected: {rel}")

        src_rel = meta["momentum_path"]
        blob = _git_show(momentum, commit, src_rel)
        if blob is None:
            problems.append(f"Momentum {commit[:7]} has no {src_rel}")
            continue
        m_sha = _sha256(_normalise(rel, blob))
        local_norm = _sha256(_normalise(rel, local_path.read_bytes()))
        if m_sha != local_norm:
            problems.append(f"differs from Momentum {commit[:7]}: {rel}")
        print(f"[file] {rel}: {'OK' if m_sha == local_norm else 'DIFF'}")

    # 2. Momentum working-tree dirtiness (warning only: pinned commit is the source of truth).
    dirty = _git_dirty(momentum, [meta["momentum_path"] for meta in manifest["files"].values()])
    if dirty:
        warnings.append("Momentum working tree has uncommitted changes in policy paths (ignored; pinned commit used)")

    # 3. Exit cut and budget cuts.
    m_config = _git_show(momentum, commit, "config.py")
    m_cfg_src = m_config.decode("utf-8") if m_config else ""
    m_exit = _int_or_float_const(m_cfg_src, "FMS_ACTION_CUT_EXIT")
    # Momentum names are amount-based (300K/200K); they are the FMS thresholds of
    # its high / mid tiers. Only thresholds are compared, never KRW amounts.
    m_high = _int_or_float_const(m_cfg_src, "FMS_ACTION_CUT_300K")
    m_mid = _int_or_float_const(m_cfg_src, "FMS_ACTION_CUT_200K")

    from src.logic.strategy import StrategyEngine

    bt_exit = float(StrategyEngine.FMS_CUT_EXIT)
    bt_high = float(StrategyEngine.FMS_CUT_ACCUM_HIGH)
    bt_mid = float(StrategyEngine.FMS_CUT_ACCUM_MID)
    print(f"[cut] exit: Momentum {m_exit} / BackTest {bt_exit}")
    print(f"[cut] budget thresholds high/mid: Momentum {m_high}/{m_mid} / BackTest {bt_high}/{bt_mid}")
    print("[note] ACCUM KRW amounts are a BackTest experiment (v1.19.0) and are not compared")
    if m_exit != bt_exit:
        problems.append(f"exit cut differs: Momentum {m_exit} vs BackTest {bt_exit}")
    if (m_high, m_mid) != (bt_high, bt_mid):
        problems.append(f"budget thresholds differ: Momentum {m_high}/{m_mid} vs BackTest {bt_high}/{bt_mid}")

    # 4. Curated L&I list.
    up_blob = _git_show(momentum, commit, "core/universe_policy.py")
    m_curated = _curated_from_source(up_blob.decode("utf-8")) if up_blob else set()
    bt_curated = _backtest_curated()
    only_m = sorted(m_curated - bt_curated)
    only_bt = sorted(bt_curated - m_curated)
    print(f"[curated] Momentum {len(m_curated)} / BackTest {len(bt_curated)}")
    if only_m:
        problems.append(f"curated only in Momentum: {only_m}")
    if only_bt:
        problems.append(f"curated only in BackTest: {only_bt}")

    print("-" * 60)
    for w in warnings:
        print(f"WARN: {w}")
    if problems:
        for p in problems:
            print(f"MISMATCH: {p}")
        print(f"RESULT: out of sync ({len(problems)} issue(s))")
        return 1
    print("RESULT: in sync with pinned Momentum commit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
