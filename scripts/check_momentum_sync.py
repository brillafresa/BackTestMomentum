#!/usr/bin/env python
"""
Read-only check: BackTest vs Momentum in two sections (v1.20.0).

[Policy & Universe Sync] (must match; mismatch -> exit 1)
  - local mirrored files vs ``policy_data/SOURCE.json`` sha256 (local edits)
  - Momentum pinned commit vs local bytes (CSVs compared after CRLF -> LF)
  - Momentum ``--momentum-ref`` (default HEAD) vs pinned copies (upstream drift)
  - curated US L&I list (``CURATED_US_LEVERAGED_INVERSE``)

[FMS Logic Sync] (watch; DIVERGED is a warning unless ``--strict-fms``)
  Static score-contract comparison of Momentum ``core/fms_features.py`` /
  ``core/indicators.py`` (at ``--momentum-ref``) vs BackTest
  ``src/logic/fms_features.py`` / ``src/logic/fms_indicators.py``:
  - production identity constants, alive_pullback params, FMS columns
  - strict AST equality (docstrings ignored) of the scorer and its in-module
    closure, the production feature helpers, and shared indicators
  - append-only: ``_symbol_features`` / ``build_panel_feature_frame`` keep
    every Momentum statement in order (BackTest lab features may be added);
    ``FEATURE_DIRECTION`` is a superset; lab keys stay out of production columns
  - ``score_production_fms_features`` default path scores with
    ``PRODUCTION_ALIVE_PULLBACK_PARAMS``
  - ``harmonize_calendar`` coverage policy is a known intentional difference

Momentum is read via ``git show <rev>:<path>`` and parsed with ``ast`` (never
imported or executed). It never writes files. ``SOURCE.json`` is not modified.

Exit codes: 0 in sync (FMS DIVERGED only warns), 1 policy mismatch or
``--strict-fms`` FMS divergence, 2 Momentum repo / commit / ref unavailable.

Usage (from repo root)::

    python scripts/check_momentum_sync.py                 # default ../Momentum, HEAD
    python scripts/check_momentum_sync.py --strict-fms
    python scripts/check_momentum_sync.py --momentum D:\\path\\Momentum --momentum-ref v5.3.0
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "policy_data" / "SOURCE.json"
CSV_SUFFIXES = (".csv",)

MOMENTUM_FMS_FEATURES = "core/fms_features.py"
MOMENTUM_INDICATORS = "core/indicators.py"
BACKTEST_FMS_FEATURES = "src/logic/fms_features.py"
BACKTEST_INDICATORS = "src/logic/fms_indicators.py"

FMS_IDENTITY_CONSTANTS = (
    "PRODUCTION_FORMULA_ID",
    "PRODUCTION_SESSION_ID",
    "PRODUCTION_SNAPSHOT_ID",
    "PRODUCTION_ALIVE_PULLBACK_PARAMS",
    "PRODUCTION_FMS_COLUMNS",
)
SCORER = "score_alive_pullback_from_params"
PRODUCTION_ENTRY = "score_production_fms_features"
PRODUCTION_PARAMS = "PRODUCTION_ALIVE_PULLBACK_PARAMS"
PRODUCTION_COLUMNS = "PRODUCTION_FMS_COLUMNS"
FEATURE_DIRECTION = "FEATURE_DIRECTION"
APPEND_ONLY_FUNCTIONS = ("_symbol_features", "build_panel_feature_frame")
NON_STRICT_NAMES = frozenset(
    set(FMS_IDENTITY_CONSTANTS) | set(APPEND_ONLY_FUNCTIONS) | {FEATURE_DIRECTION, PRODUCTION_ENTRY}
)
KNOWN_INTENTIONAL_INDICATORS: Dict[str, str] = {
    "harmonize_calendar": "native as-of calendar, no coverage drop",
}
KNOWN_INTENTIONAL_TAG = "known intentional difference (v1.13.16)"

FMS_IN_SYNC = "IN SYNC"
FMS_DIVERGED = "DIVERGED (experimental)"

sys.path.insert(0, str(REPO_ROOT))


@dataclass
class FmsSyncReport:
    """Result of the static FMS score-contract comparison."""

    diverged: List[str] = field(default_factory=list)
    info: List[str] = field(default_factory=list)
    passed: List[str] = field(default_factory=list)

    @property
    def in_sync(self) -> bool:
        return not self.diverged

    @property
    def verdict(self) -> str:
        return FMS_IN_SYNC if self.in_sync else FMS_DIVERGED


# --- shared helpers ---------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalise(rel: str, data: bytes) -> bytes:
    if rel.endswith(CSV_SUFFIXES):
        return data.replace(b"\r\n", b"\n")
    return data


def _git(momentum: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(momentum), *args], capture_output=True)


def _git_show(momentum: Path, rev: str, rel: str) -> Optional[bytes]:
    proc = _git(momentum, "show", f"{rev}:{rel}")
    return proc.stdout if proc.returncode == 0 else None


def _git_resolve(momentum: Path, rev: str) -> Optional[str]:
    proc = _git(momentum, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}")
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", errors="replace").strip() or None


def _git_dirty(momentum: Path, rels: List[str]) -> List[str]:
    proc = _git(momentum, "status", "--porcelain", "--", *rels)
    text = proc.stdout.decode("utf-8", errors="replace")
    return [line for line in text.splitlines() if line.strip()]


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


def _backtest_curated() -> Set[str]:
    from src.logic.universe_policy import CURATED_US_LEVERAGED_INVERSE

    return {str(s).strip().upper() for s in CURATED_US_LEVERAGED_INVERSE}


# --- [Policy & Universe Sync] pure logic ------------------------------------


def policy_head_drift(
    pinned_blobs: Mapping[str, Optional[bytes]],
    head_blobs: Mapping[str, Optional[bytes]],
    ref_label: str,
) -> List[str]:
    """Return mismatches where Momentum ``ref_label`` differs from the pinned copy.

    Keys are BackTest-relative paths (CSV suffix decides CRLF normalisation).
    """
    problems: List[str] = []
    for rel, pinned in pinned_blobs.items():
        head = head_blobs.get(rel)
        if pinned is None:
            problems.append(f"pinned commit has no source for {rel}")
            continue
        if head is None:
            problems.append(f"Momentum {ref_label} has no source for {rel}")
            continue
        if _normalise(rel, head) != _normalise(rel, pinned):
            problems.append(f"Momentum {ref_label} drifted from pinned copy: {rel}")
    return problems


# --- [FMS Logic Sync] pure logic --------------------------------------------


def _top_level(src: str) -> Dict[str, ast.stmt]:
    defs: Dict[str, ast.stmt] = {}
    for node in ast.parse(src).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    defs[t.id] = node
    return defs


def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _without_docstrings(node: ast.AST) -> ast.AST:
    clone = copy.deepcopy(node)
    for n in ast.walk(clone):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if n.body and _is_docstring(n.body[0]):
                n.body = n.body[1:] or [ast.Pass()]
    return clone


def _dump(node: ast.AST) -> str:
    return ast.dump(_without_docstrings(node))


def _body_dumps(fn: ast.stmt) -> List[str]:
    body = list(getattr(fn, "body", []))
    if body and _is_docstring(body[0]):
        body = body[1:]
    return [_dump(stmt) for stmt in body]


def _is_ordered_subsequence(sub: List[str], seq: List[str]) -> bool:
    it = iter(seq)
    return all(any(s == x for x in it) for s in sub)


def _referenced(node: ast.AST, names: Iterable[str]) -> Set[str]:
    wanted = set(names)
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in wanted}


def _closure(defs: Mapping[str, ast.stmt], roots: Iterable[str]) -> Set[str]:
    """Top-level names reachable from ``roots`` (roots included when defined)."""
    seen: Set[str] = set()
    stack = [r for r in roots if r in defs]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        stack.extend(_referenced(defs[name], defs) - seen)
    return seen


def _assigned_value(node: ast.stmt) -> Optional[ast.AST]:
    return getattr(node, "value", None) if isinstance(node, (ast.Assign, ast.AnnAssign)) else None


def _literal(node: ast.stmt) -> Any:
    value = _assigned_value(node)
    if value is None:
        return ("<not an assignment>", _dump(node))
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return ("<expr>", ast.dump(value))


def _calls(fn: ast.AST, name: str) -> bool:
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name
        for n in ast.walk(fn)
    )


def _production_entry_problem(defs: Mapping[str, ast.stmt], side: str) -> Optional[str]:
    fn = defs.get(PRODUCTION_ENTRY)
    if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return f"{side} {PRODUCTION_ENTRY}: missing"
    if not _calls(fn, SCORER):
        return f"{side} {PRODUCTION_ENTRY}: does not call {SCORER}"
    if PRODUCTION_PARAMS not in _referenced(fn, {PRODUCTION_PARAMS}):
        return f"{side} {PRODUCTION_ENTRY}: default path does not use {PRODUCTION_PARAMS}"
    args = fn.args
    named = args.posonlyargs + args.args
    defaults = dict(zip([a.arg for a in named[len(named) - len(args.defaults):]], args.defaults))
    defaults.update({a.arg: d for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None})
    if any(a.arg == "params" for a in named + args.kwonlyargs):
        default = defaults.get("params")
        if not (isinstance(default, ast.Constant) and default.value is None):
            return f"{side} {PRODUCTION_ENTRY}: params must default to None"
    return None


def _compare_features(
    m: Mapping[str, ast.stmt], b: Mapping[str, ast.stmt], report: FmsSyncReport
) -> None:
    for name in FMS_IDENTITY_CONSTANTS:
        if name not in m or name not in b:
            report.diverged.append(f"{name}: missing in {'Momentum' if name not in m else 'BackTest'}")
        elif _literal(m[name]) != _literal(b[name]):
            report.diverged.append(f"{name}: value differs")
        else:
            report.passed.append(f"[const] {name}")

    strict = (_closure(m, [SCORER]) | (_closure(m, APPEND_ONLY_FUNCTIONS))) - NON_STRICT_NAMES
    if SCORER not in m:
        report.diverged.append(f"{SCORER}: missing in Momentum")
    for name in sorted(strict):
        if name not in b:
            report.diverged.append(f"fms_features.{name}: missing in BackTest")
        elif _dump(m[name]) != _dump(b[name]):
            report.diverged.append(f"fms_features.{name}: AST differs")
    report.passed.append(f"[strict] fms_features: {len(strict)} scorer/feature definitions compared")

    for name in APPEND_ONLY_FUNCTIONS:
        mf, bf = m.get(name), b.get(name)
        if not isinstance(mf, ast.FunctionDef) or not isinstance(bf, ast.FunctionDef):
            report.diverged.append(f"{name}: missing function")
            continue
        if ast.dump(mf.args) != ast.dump(bf.args) or [ast.dump(d) for d in mf.decorator_list] != [
            ast.dump(d) for d in bf.decorator_list
        ]:
            report.diverged.append(f"{name}: signature differs")
        elif not _is_ordered_subsequence(_body_dumps(mf), _body_dumps(bf)):
            report.diverged.append(f"{name}: Momentum statements not preserved in order (append-only)")
        else:
            report.passed.append(f"[append-only] {name}")

    if FEATURE_DIRECTION not in m or FEATURE_DIRECTION not in b:
        report.diverged.append(f"{FEATURE_DIRECTION}: missing")
    else:
        md, bd = _literal(m[FEATURE_DIRECTION]), _literal(b[FEATURE_DIRECTION])
        if not isinstance(md, dict) or not isinstance(bd, dict):
            report.diverged.append(f"{FEATURE_DIRECTION}: not a literal dict")
        else:
            changed = sorted(k for k, v in md.items() if bd.get(k) != v)
            lab_keys = set(bd) - set(md)
            prod_cols = _literal(b[PRODUCTION_COLUMNS]) if PRODUCTION_COLUMNS in b else ()
            leaked = sorted(lab_keys & set(prod_cols if isinstance(prod_cols, (tuple, list)) else ()))
            if changed:
                report.diverged.append(f"{FEATURE_DIRECTION}: Momentum keys missing/changed {changed}")
            if leaked:
                report.diverged.append(f"{FEATURE_DIRECTION}: lab keys in {PRODUCTION_COLUMNS} {leaked}")
            if not changed and not leaked:
                report.passed.append(
                    f"[superset] {FEATURE_DIRECTION} (+{len(lab_keys)} BackTest lab keys)"
                )

    entry_problems = [
        p for p in (_production_entry_problem(m, "Momentum"), _production_entry_problem(b, "BackTest")) if p
    ]
    report.diverged.extend(entry_problems)
    if not entry_problems:
        report.passed.append(f"[contract] {PRODUCTION_ENTRY} default -> {PRODUCTION_PARAMS}")


def _compare_indicators(
    mi: Mapping[str, ast.stmt], bi: Mapping[str, ast.stmt], report: FmsSyncReport
) -> None:
    known = set(KNOWN_INTENTIONAL_INDICATORS)
    known_closure = _closure(mi, known)
    compared = 0
    for name in sorted(mi):
        if name in known:
            continue
        if name not in bi:
            if name not in known_closure:
                report.diverged.append(f"indicators.{name}: missing in BackTest")
            continue
        compared += 1
        if _dump(mi[name]) != _dump(bi[name]):
            report.diverged.append(f"indicators.{name}: AST differs")
    report.passed.append(f"[strict] indicators: {compared} shared definitions compared")

    for name, why in KNOWN_INTENTIONAL_INDICATORS.items():
        if name not in mi or name not in bi:
            report.diverged.append(f"indicators.{name}: missing in {'Momentum' if name not in mi else 'BackTest'}")
            continue
        if _dump(mi[name]) != _dump(bi[name]):
            helpers = sorted(n for n in known_closure - known if n not in bi)
            extra = f"; Momentum-only helpers {helpers}" if helpers else ""
            report.info.append(f"indicators.{name}: {KNOWN_INTENTIONAL_TAG} - {why}{extra}")


def compare_fms_sources(
    momentum_features: str,
    backtest_features: str,
    momentum_indicators: str,
    backtest_indicators: str,
) -> FmsSyncReport:
    """Static FMS score-contract comparison over source strings (no execution)."""
    report = FmsSyncReport()
    try:
        m, b = _top_level(momentum_features), _top_level(backtest_features)
        mi, bi = _top_level(momentum_indicators), _top_level(backtest_indicators)
    except SyntaxError as exc:
        report.diverged.append(f"source parse error: {exc}")
        return report
    _compare_features(m, b, report)
    _compare_indicators(mi, bi, report)
    return report


# --- CLI --------------------------------------------------------------------


def _policy_section(
    momentum: Path, manifest: Dict[str, Any], commit: str, ref: str, ref_sha: str
) -> List[str]:
    problems: List[str] = []
    files: Dict[str, Dict[str, Any]] = manifest["files"]
    pinned_blobs: Dict[str, Optional[bytes]] = {}
    head_blobs: Dict[str, Optional[bytes]] = {}
    for rel, meta in files.items():
        local_path = REPO_ROOT / rel
        pinned = _git_show(momentum, commit, meta["momentum_path"])
        pinned_blobs[rel] = pinned
        head_blobs[rel] = _git_show(momentum, ref_sha, meta["momentum_path"])
        if not local_path.exists():
            problems.append(f"missing local file: {rel}")
            print(f"  [file] {rel}: MISSING")
            continue
        local = local_path.read_bytes()
        if _sha256(local) != meta["sha256"]:
            problems.append(f"local edit detected: {rel}")
        if pinned is None:
            problems.append(f"Momentum {commit[:7]} has no {meta['momentum_path']}")
            print(f"  [file] {rel}: MISSING at pinned")
            continue
        ok = _normalise(rel, pinned) == _normalise(rel, local)
        if not ok:
            problems.append(f"differs from Momentum {commit[:7]}: {rel}")
        print(f"  [file] {rel}: {'OK' if ok else 'DIFF'} (pinned {commit[:7]})")

    ref_label = f"{ref} {ref_sha[:7]}"
    drift = policy_head_drift(pinned_blobs, head_blobs, ref_label)
    drifted = {rel for rel in files if any(rel in p for p in drift)}
    for rel in files:
        print(f"  [head] {rel}: {'DRIFT' if rel in drifted else 'OK'} ({ref_label})")
    problems.extend(drift)

    up_blob = pinned_blobs.get("src/logic/universe_policy.py")
    m_curated = _curated_from_source(up_blob.decode("utf-8")) if up_blob else set()
    bt_curated = _backtest_curated()
    only_m = sorted(m_curated - bt_curated)
    only_bt = sorted(bt_curated - m_curated)
    print(f"  [curated] Momentum {len(m_curated)} / BackTest {len(bt_curated)}")
    if only_m:
        problems.append(f"curated only in Momentum: {only_m}")
    if only_bt:
        problems.append(f"curated only in BackTest: {only_bt}")

    dirty = _git_dirty(momentum, [meta["momentum_path"] for meta in files.values()])
    if dirty:
        print("  WARN: Momentum working tree has uncommitted policy changes (ignored; git revisions used)")
    return problems


def _fms_section(momentum: Path, ref_sha: str) -> FmsSyncReport:
    m_feat = _git_show(momentum, ref_sha, MOMENTUM_FMS_FEATURES)
    m_ind = _git_show(momentum, ref_sha, MOMENTUM_INDICATORS)
    if m_feat is None or m_ind is None:
        report = FmsSyncReport()
        missing = [p for p, blob in ((MOMENTUM_FMS_FEATURES, m_feat), (MOMENTUM_INDICATORS, m_ind)) if blob is None]
        report.diverged.append(f"Momentum {ref_sha[:7]} has no {missing}")
        return report
    return compare_fms_sources(
        m_feat.decode("utf-8"),
        (REPO_ROOT / BACKTEST_FMS_FEATURES).read_text(encoding="utf-8"),
        m_ind.decode("utf-8"),
        (REPO_ROOT / BACKTEST_INDICATORS).read_text(encoding="utf-8"),
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n", 1)[0])
    parser.add_argument(
        "--momentum",
        default=str(REPO_ROOT.parent / "Momentum"),
        help="path to the Momentum repository (default: sibling folder ../Momentum)",
    )
    parser.add_argument(
        "--momentum-ref",
        default="HEAD",
        help="Momentum revision for upstream drift + FMS comparison (default: HEAD)",
    )
    parser.add_argument(
        "--strict-fms",
        action="store_true",
        help="treat FMS Logic Sync DIVERGED as failure (exit 1)",
    )
    args = parser.parse_args(argv)
    momentum = Path(args.momentum).resolve()

    if not MANIFEST.exists():
        print("FAIL: policy_data/SOURCE.json missing")
        return 1
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    commit: str = manifest["momentum_commit"]

    if not (momentum / ".git").exists():
        print(f"ERROR: not a git repository: {momentum}")
        return 2
    if _git_resolve(momentum, commit) is None:
        print(f"ERROR: pinned commit {commit[:7]} not found in {momentum}")
        return 2
    ref_sha = _git_resolve(momentum, args.momentum_ref)
    if ref_sha is None:
        print(f"ERROR: ref {args.momentum_ref!r} not found in {momentum}")
        return 2

    print(f"Momentum: {momentum}")
    print(f"Pinned:   {manifest['momentum_version']} {commit[:7]}")
    print(f"Ref:      {args.momentum_ref} {ref_sha[:7]}")
    print("-" * 60)

    print("[Policy & Universe Sync]")
    policy_problems = _policy_section(momentum, manifest, commit, args.momentum_ref, ref_sha)
    for p in policy_problems:
        print(f"  MISMATCH: {p}")
    print(f"  RESULT: {'IN SYNC' if not policy_problems else 'MISMATCH'}")
    print("-" * 60)

    print(f"[FMS Logic Sync] (Momentum {args.momentum_ref} {ref_sha[:7]})")
    fms = _fms_section(momentum, ref_sha)
    for line in fms.passed:
        print(f"  {line}: OK")
    for line in fms.info:
        print(f"  INFO: {line}")
    for line in fms.diverged:
        print(f"  DIVERGED: {line}")
    print(f"  RESULT: {fms.verdict}")
    print("-" * 60)

    fms_fail = args.strict_fms and not fms.in_sync
    if not fms.in_sync and not args.strict_fms:
        print("WARN: FMS logic diverged (warning only; use --strict-fms to enforce)")
    if policy_problems or fms_fail:
        print("RESULT: out of sync")
        return 1
    print("RESULT: in sync")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
