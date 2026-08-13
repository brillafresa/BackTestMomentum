"""
Launch S0/R1/R2/R3 full-year fixed-window stress in parallel (one process per tag).

Usage (repo root):
  python scripts/launch_reset_full_stress.py
  python scripts/launch_reset_full_stress.py --wait
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "analysis" / "reset_full_stress_jobs"
PY = sys.executable

# One lever family each vs shared S0 control.
JOBS: List[Tuple[str, List[str]]] = [
    (
        "S0_rank20",
        [
            "--tag",
            "S0_rank20",
            "--entry-rank",
            "20",
            "--bottom-bucket",
            "100000",
            "--cooldown-days",
            "0",
            "--quiet",
        ],
    ),
    (
        "R1_rank10",
        [
            "--tag",
            "R1_rank10",
            "--entry-rank",
            "10",
            "--bottom-bucket",
            "100000",
            "--cooldown-days",
            "0",
            "--quiet",
        ],
    ),
    (
        "R2_bottom0",
        [
            "--tag",
            "R2_bottom0",
            "--entry-rank",
            "20",
            "--bottom-bucket",
            "0",
            "--cooldown-days",
            "0",
            "--quiet",
        ],
    ),
    (
        "R3_cd3",
        [
            "--tag",
            "R3_cd3",
            "--entry-rank",
            "20",
            "--bottom-bucket",
            "100000",
            "--cooldown-days",
            "3",
            "--quiet",
        ],
    ),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true", help="Block until all jobs finish")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    procs: Dict[str, subprocess.Popen] = {}
    for name, extra in JOBS:
        log_path = OUT / f"{name}.log"
        cmd = [PY, str(ROOT / "scripts" / "run_reset_fixed_windows.py"), *extra]
        log_f = open(log_path, "w", encoding="utf-8")
        print(f"START {name} -> {log_path}", flush=True)
        procs[name] = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
        )
        # Stagger FX/cache warm a bit
        time.sleep(5)

    meta = {
        "jobs": {n: {"pid": p.pid, "log": str(OUT / f"{n}.log")} for n, p in procs.items()},
        "note": "Compare when all reset_stress_*.json exist: python scripts/reset_compare_all.py",
    }
    (OUT / "pids.json").write_text(
        __import__("json").dumps(meta, indent=2), encoding="utf-8"
    )

    if not args.wait:
        print("Launched in background. Monitor logs under", OUT)
        print("When done: python scripts/reset_compare_all.py")
        return 0

    rc = 0
    for name, p in procs.items():
        code = p.wait()
        print(f"DONE {name} exit={code}", flush=True)
        if code != 0:
            rc = code
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
