"""Purge / archive obsolete backtest artifacts by FMS fingerprint.

Dry-run by default. Never touches data/, tests/fixtures/, or handoff exports.
Does NOT modify any Momentum upstream repository.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logic.fms_fingerprint import production_fingerprint  # noqa: E402
from src.logic.fms_lab.session import BUDGETS  # noqa: E402

LOGS = ROOT / "logs"
ARCHIVE = LOGS / "archive"
KEEP_NAMES = {
    "README.md",
    "fms_lab",  # lab dir handled selectively
}


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def fingerprint_from_snapshot_dir(run_dir: Path) -> Optional[str]:
    files = sorted(run_dir.glob("snapshot_*.json"))
    if not files:
        return None
    data = _read_json(files[0])
    if not data:
        return None
    return data.get("scorer_fingerprint") or data.get("production_fingerprint")


def list_snapshot_batches() -> List[Dict[str, Any]]:
    snap_root = LOGS / "snapshots"
    out: List[Dict[str, Any]] = []
    if not snap_root.exists():
        return out
    for sim in sorted(snap_root.iterdir()):
        if not sim.is_dir():
            continue
        for run in sorted(sim.glob("run_*")):
            fp = fingerprint_from_snapshot_dir(run)
            out.append(
                {
                    "path": str(run),
                    "simulation_id": sim.name,
                    "run": run.name,
                    "fingerprint": fp,
                    "legacy": fp is None,
                }
            )
    return out


def plan_purge(
    *,
    keep_fp: str,
    legacy_as_obsolete: bool,
) -> List[Dict[str, Any]]:
    actions: List[Dict[str, Any]] = []
    for batch in list_snapshot_batches():
        fp = batch["fingerprint"]
        obsolete = False
        if fp is None and legacy_as_obsolete:
            obsolete = True
        elif fp is not None and fp != keep_fp:
            obsolete = True
        if obsolete:
            actions.append({**batch, "action": "archive_or_delete"})

    state = LOGS / "simulation_state.json"
    if state.exists():
        meta = (_read_json(state) or {}).get("metadata") or {}
        fp = meta.get("scorer_fingerprint") or meta.get("production_fingerprint")
        if fp is None and legacy_as_obsolete:
            actions.append(
                {
                    "path": str(state),
                    "fingerprint": None,
                    "legacy": True,
                    "action": "archive_or_delete",
                }
            )
        elif fp is not None and fp != keep_fp:
            actions.append(
                {
                    "path": str(state),
                    "fingerprint": fp,
                    "legacy": False,
                    "action": "archive_or_delete",
                }
            )

    analysis = LOGS / "analysis"
    if analysis.exists():
        for p in analysis.glob("alpha_analysis_*.json"):
            data = _read_json(p) or {}
            fp = data.get("production_fingerprint") or data.get("scorer_fingerprint")
            # Older reports lack fingerprint → legacy
            if fp is None and legacy_as_obsolete:
                actions.append(
                    {
                        "path": str(p),
                        "fingerprint": None,
                        "legacy": True,
                        "action": "archive_or_delete",
                    }
                )
            elif fp is not None and fp != keep_fp:
                actions.append(
                    {
                        "path": str(p),
                        "fingerprint": fp,
                        "legacy": False,
                        "action": "archive_or_delete",
                    }
                )
    return actions


def _archive_dest(fp_key: str) -> Path:
    return ARCHIVE / (fp_key or "legacy_unknown")


def apply_actions(
    actions: List[Dict[str, Any]], *, mode: str, execute: bool
) -> None:
    for a in actions:
        src = Path(a["path"])
        if not src.exists():
            continue
        key = a.get("fingerprint") or "legacy_unknown"
        dest_root = _archive_dest(str(key))
        try:
            rel = src.relative_to(LOGS)
        except ValueError:
            rel = Path(src.name)
        dest = dest_root / rel
        print(f"{'[EXECUTE]' if execute else '[DRY-RUN]'} {mode}: {src} -> {dest}")
        if not execute:
            continue
        if mode == "archive":
            dest.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.move(str(src), str(dest))
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dest))
        elif mode == "delete":
            if src.is_dir():
                shutil.rmtree(src)
            else:
                src.unlink()
        else:
            raise ValueError(mode)


def trim_archive(max_fps: int, *, execute: bool) -> None:
    if not ARCHIVE.exists():
        return
    fps = sorted(
        [p for p in ARCHIVE.iterdir() if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in fps[max_fps:]:
        print(f"{'[EXECUTE]' if execute else '[DRY-RUN]'} trim archive: {old}")
        if execute:
            shutil.rmtree(old)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--keep-fingerprint",
        default=None,
        help="Keep this scorer/production fingerprint (default: current PRODUCTION)",
    )
    ap.add_argument(
        "--legacy-as-obsolete",
        action="store_true",
        help="Treat missing-fingerprint artifacts as obsolete",
    )
    ap.add_argument(
        "--mode",
        choices=("archive", "delete"),
        default="archive",
    )
    ap.add_argument(
        "--execute",
        action="store_true",
        help="Apply changes (default is dry-run)",
    )
    args = ap.parse_args()
    keep = args.keep_fingerprint or production_fingerprint()
    print(f"keep_fingerprint={keep}")
    actions = plan_purge(
        keep_fp=keep, legacy_as_obsolete=args.legacy_as_obsolete
    )
    print(f"planned_actions={len(actions)}")
    apply_actions(actions, mode=args.mode, execute=args.execute)
    trim_archive(BUDGETS["max_archive_fingerprints"], execute=args.execute)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
