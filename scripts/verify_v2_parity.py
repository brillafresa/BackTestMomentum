"""Bit-level parity gate for champion presets.

Runs the full-period production ``Backtester`` on the shared FMS cache and
compares every ledger against an immutable reference artifact:

- ``v2.1.0``       (default T2 rearm)  vs  ``logs/trailing_rearm/runs/T2__FIFO``
- ``v2.0.0``       (frozen B0 champion) vs  ``logs/phase2_tuning/wave45/runs/full__W45D_P4_TrailMid``
- ``legacy_v125``  (plain v1.25.0)     vs  ``logs/final_gate_v113_vs_v125/runs/full__v125_prod``

Compared with exact equality (``check_exact=True``): ``equity_curve.parquet``,
``fills.parquet``, ``status_events.parquet``, plus ``final_equity`` and row counts
from ``run_meta.json``. Any mismatch exits 1. Nothing is tolerated.
Reference artifacts are read only and never rewritten.

Outputs go to ``logs/v2_parity/`` (gitignored).

Usage::

    python scripts/verify_v2_parity.py                  # all presets, 2 workers
    python scripts/verify_v2_parity.py --preset v2.1.0  # one preset
    python scripts/verify_v2_parity.py --compare-only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.final_gate.run_final_gate import _extract_equity_curve  # noqa: E402
from src.data.fx_loader import load_fx_for_fms  # noqa: E402
from src.data.storage import StorageManager  # noqa: E402
from src.engine.backtester import Backtester  # noqa: E402
from src.engine.fms_cache import CachedFmsProvider  # noqa: E402
from src.logic.champion_rules import (  # noqa: E402
    PRESET_LEGACY_V125,
    PRESET_V200,
    PRESET_V210,
)
from src.logic.fms_features import PRODUCTION_FORMULA_ID  # noqa: E402

START = "2018-01-01"
END = "2026-12-07"
INITIAL_CAPITAL = 300_000_000.0
DATA_DIR = "data"
CACHE_DIR = ROOT / "logs" / "fms_lab" / "stage3_prefilter" / "cache_pure"
OUT_ROOT = ROOT / "logs" / "v2_parity"

REFERENCES: Dict[str, Path] = {
    PRESET_V210: ROOT / "logs" / "trailing_rearm" / "runs" / "T2__FIFO",
    PRESET_V200: ROOT / "logs" / "phase2_tuning" / "wave45" / "runs" / "full__W45D_P4_TrailMid",
    PRESET_LEGACY_V125: ROOT / "logs" / "final_gate_v113_vs_v125" / "runs" / "full__v125_prod",
}
LEDGERS = ("equity_curve.parquet", "fills.parquet", "status_events.parquet")


@dataclass(frozen=True)
class Job:
    preset: str
    out_dir: str


def _run_preset(job: Job) -> Dict[str, Any]:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    out_dir = Path(job.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    storage = StorageManager(data_dir=DATA_DIR)
    fx_usd, fx_jpy, fx_hkd = load_fx_for_fms()
    start_ts = pd.Timestamp(START)
    end_ts = pd.Timestamp(END)
    provider = CachedFmsProvider(
        cache_dir=CACHE_DIR,
        formula_id=PRODUCTION_FORMULA_ID,
        start=start_ts,
        end=end_ts,
        universe_subdir="universe_prod",
        extra_columns=("Vol20_Ann",),
    )
    bt = Backtester(
        start_date=start_ts,
        end_date=end_ts,
        initial_capital=INITIAL_CAPITAL,
        storage=storage,
        simulation_id=f"v2_parity_{job.preset}",
        run_id=1,
        fx_usdkrw=fx_usd,
        fx_jpykrw=fx_jpy,
        fx_hkdkrw=fx_hkd,
        seed_symbols=[],
        fms_formula_id=PRODUCTION_FORMULA_ID,
        entry_gate=None,
        write_snapshots=False,
        write_state=False,
        fms_provider=provider,
        log_dir=str(out_dir / "bt_logs"),
        initial_snapshot_path=None,
        strategy_preset=job.preset,
    )
    bt.run()
    wall = time.perf_counter() - t0

    eq_df = _extract_equity_curve(bt.history)
    eq_df.to_parquet(out_dir / "equity_curve.parquet", index=False)
    fills_df = pd.DataFrame(bt.fills)
    if not fills_df.empty:
        fills_df["date"] = pd.to_datetime(fills_df["date"]).dt.normalize()
    fills_df.to_parquet(out_dir / "fills.parquet", index=False)
    events_df = pd.DataFrame(bt.status_events)
    if not events_df.empty:
        events_df["date"] = pd.to_datetime(events_df["date"]).dt.normalize()
    events_df.to_parquet(out_dir / "status_events.parquet", index=False)

    meta = {
        "preset": job.preset,
        "strategy_preset": bt.strategy_preset,
        "engine": type(bt.strategy).__name__,
        "start": START,
        "end": END,
        "n_days": int(len(eq_df)),
        "final_equity": float(eq_df["equity"].iloc[-1]) if len(eq_df) else INITIAL_CAPITAL,
        "n_fills": int(len(fills_df)),
        "n_status_events": int(len(events_df)),
        "wall_sec": round(wall, 2),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _load(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def compare_to_reference(preset: str, candidate_dir: Path) -> Dict[str, Any]:
    ref_dir = REFERENCES[preset]
    report: Dict[str, Any] = {"preset": preset, "reference": str(ref_dir), "ledgers": {}, "ok": True}
    for name in LEDGERS:
        ref = _load(ref_dir / name)
        cand = _load(candidate_dir / name)
        entry: Dict[str, Any] = {"rows_ref": len(ref), "rows_cand": len(cand)}
        try:
            pd.testing.assert_frame_equal(ref.reset_index(drop=True), cand.reset_index(drop=True), check_exact=True)
            entry["match"] = True
        except AssertionError as exc:
            entry["match"] = False
            entry["detail"] = str(exc).splitlines()[:6]
            report["ok"] = False
        report["ledgers"][name] = entry

    ref_meta = json.loads((ref_dir / "run_meta.json").read_text(encoding="utf-8"))
    cand_meta = json.loads((candidate_dir / "run_meta.json").read_text(encoding="utf-8"))
    scalar = {
        "final_equity": (ref_meta["final_equity"], cand_meta["final_equity"]),
        "n_fills": (ref_meta["n_fills"], cand_meta["n_fills"]),
        "n_status_events": (ref_meta["n_status_events"], cand_meta["n_status_events"]),
    }
    report["scalars"] = {k: {"ref": a, "cand": b, "match": a == b} for k, (a, b) in scalar.items()}
    if not all(v["match"] for v in report["scalars"].values()):
        report["ok"] = False
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Champion bit-level parity gate")
    parser.add_argument(
        "--preset",
        choices=[PRESET_V210, PRESET_V200, PRESET_LEGACY_V125],
        default=None,
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args(argv)

    presets = (
        [args.preset]
        if args.preset
        else [PRESET_V210, PRESET_V200, PRESET_LEGACY_V125]
    )
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    jobs = [Job(preset=p, out_dir=str(OUT_ROOT / p)) for p in presets]

    if not args.compare_only:
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for job, meta in zip(jobs, pool.map(_run_preset, jobs)):
                print(f"[run] {job.preset} engine={meta['engine']} final_equity={meta['final_equity']:.2f}")

    reports = [compare_to_reference(p, OUT_ROOT / p) for p in presets]
    (OUT_ROOT / "parity_report.json").write_text(json.dumps(reports, indent=2, default=str), encoding="utf-8")
    for r in reports:
        status = "PASS" if r["ok"] else "FAIL"
        print(f"[{status}] {r['preset']} vs {Path(r['reference']).name}")
        for name, entry in r["ledgers"].items():
            print(f"    {name}: match={entry['match']} rows={entry['rows_cand']}/{entry['rows_ref']}")
        for k, v in r["scalars"].items():
            print(f"    {k}: match={v['match']} cand={v['cand']} ref={v['ref']}")
    return 0 if all(r["ok"] for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
