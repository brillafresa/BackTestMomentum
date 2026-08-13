"""
Launch S0/R1/R2/R3 full-year fixed-window stress.

Default: **sequential** (one tag at a time) to avoid RAM OOM from 4× full-universe FMS.
Optional: --parallel (not recommended on 16–32GB machines).

Usage (repo root):
  python scripts/launch_reset_full_stress.py
  python scripts/launch_reset_full_stress.py --wait
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "analysis" / "reset_full_stress_jobs"
PY = sys.executable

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


def run_one(name: str, extra: List[str]) -> int:
    log_path = OUT / f"{name}.log"
    cmd = [PY, str(ROOT / "scripts" / "run_reset_fixed_windows.py"), *extra]
    print(f"START {name} -> {log_path}", flush=True)
    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
        )
        meta_path = OUT / "pids.json"
        meta = {"mode": "sequential", "current": name, "pid": proc.pid, "log": str(log_path)}
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        code = proc.wait()
    print(f"DONE {name} exit={code}", flush=True)
    return code


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--parallel",
        action="store_true",
        help="Run all tags at once (may OOM on full universe)",
    )
    ap.add_argument(
        "--wait",
        action="store_true",
        help="With --parallel, block until all finish. Sequential always waits.",
    )
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if not args.parallel:
        rc = 0
        for name, extra in JOBS:
            code = run_one(name, extra)
            if code != 0:
                rc = code
                print(f"ABORT after {name} failure; remaining jobs skipped", flush=True)
                break
        print("When done: python scripts/reset_compare_all.py", flush=True)
        return rc

    # Parallel path (legacy / high-RAM only)
    procs: Dict[str, subprocess.Popen] = {}
    logs = []
    for name, extra in JOBS:
        log_path = OUT / f"{name}.log"
        cmd = [PY, str(ROOT / "scripts" / "run_reset_fixed_windows.py"), *extra]
        log_f = open(log_path, "w", encoding="utf-8")
        logs.append(log_f)
        print(f"START {name} -> {log_path}", flush=True)
        procs[name] = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=log_f, stderr=subprocess.STDOUT, text=True
        )
        time.sleep(5)
    (OUT / "pids.json").write_text(
        json.dumps(
            {
                "mode": "parallel",
                "jobs": {n: {"pid": p.pid, "log": str(OUT / f"{n}.log")} for n, p in procs.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if not args.wait:
        print("Launched in background. Monitor logs under", OUT)
        return 0
    rc = 0
    for name, p in procs.items():
        code = p.wait()
        print(f"DONE {name} exit={code}", flush=True)
        if code != 0:
            rc = code
    for f in logs:
        f.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
