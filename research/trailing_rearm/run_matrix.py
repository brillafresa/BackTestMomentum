"""Run the Stage-1 trailing rearm matrix (7 policies x FIFO/AVG_COST).

Usage:
    python -m research.trailing_rearm.run_matrix --cache-dir logs/fms_lab/stage3_prefilter/cache_pure --start 2018-01-01 --end 2026-12-07 --workers 4
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from research.final_gate.run_final_gate import _extract_equity_curve
from research.trailing_rearm.backtester_avg_cost import AvgCostBacktester, FifoRearmBacktester
from research.trailing_rearm.policies import COST_BASES, POLICY_IDS
from research.trailing_rearm.strategy_rearm import RearmStrategyEngine
from src.data.fx_loader import load_fx_for_fms
from src.data.storage import StorageManager
from src.engine.fms_cache import CachedFmsProvider
from src.logic.champion_rules import ChampionRules, PRESET_V200
from src.logic.fms_features import PRODUCTION_FORMULA_ID

DEFAULT_CACHE_DIR = Path("logs/fms_lab/stage3_prefilter/cache_pure")
DEFAULT_OUT_ROOT = Path("logs/trailing_rearm")
DEFAULT_START = "2018-01-01"
DEFAULT_END = "2026-12-07"
INITIAL_CAPITAL = 300_000_000.0


def _run_one_job(job: Dict[str, Any]) -> Dict[str, Any]:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("src.engine.backtester").setLevel(logging.ERROR)
    logging.getLogger("src.engine.fms_cache").setLevel(logging.ERROR)

    policy_id = str(job["policy_id"])
    cost_basis = str(job["cost_basis"])
    start_ts = pd.Timestamp(job["start"])
    end_ts = pd.Timestamp(job["end"])
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    storage = StorageManager(data_dir=job["data_dir"])
    # Do not pass data_dir / master_list: CachedFmsProvider auto_build stays off.
    provider = CachedFmsProvider(
        cache_dir=Path(job["cache_dir"]),
        formula_id=PRODUCTION_FORMULA_ID,
        start=start_ts,
        end=end_ts,
        universe_subdir="universe_prod",
        extra_columns=("Vol20_Ann",),
    )

    bt_cls = AvgCostBacktester if cost_basis == "AVG_COST" else FifoRearmBacktester
    bt = bt_cls(
        start_date=start_ts,
        end_date=end_ts,
        initial_capital=float(job["initial_capital"]),
        storage=storage,
        simulation_id=f"trailing_rearm_{policy_id}_{cost_basis}",
        run_id=1,
        fx_usdkrw=job["fx_usd"],
        fx_jpykrw=job["fx_jpy"],
        fx_hkdkrw=job["fx_hkd"],
        seed_symbols=[],
        fms_formula_id=PRODUCTION_FORMULA_ID,
        entry_gate=None,
        write_snapshots=False,
        write_state=False,
        fms_provider=provider,
        log_dir=str(out_dir / "bt_logs"),
        strategy_preset=PRESET_V200,  # frozen B0; do not inherit the v2.1.0 default
    )
    bt.strategy = RearmStrategyEngine(policy_id, rules=ChampionRules())
    bt.run()
    wall_sec = time.perf_counter() - t0

    eq_df = _extract_equity_curve(bt.history)
    eq_df.to_parquet(out_dir / "equity_curve.parquet", index=False)

    fills_df = pd.DataFrame(bt.fills)
    if fills_df.empty:
        fills_df = pd.DataFrame(
            columns=[
                "date",
                "ticker",
                "side",
                "quantity",
                "price",
                "fx",
                "amount_krw",
                "reason",
                "liquidation_reason",
                "position_closed",
            ]
        )
    else:
        fills_df["date"] = pd.to_datetime(fills_df["date"]).dt.normalize()
    fills_df.to_parquet(out_dir / "fills.parquet", index=False)

    events_df = pd.DataFrame(bt.status_events)
    if events_df.empty:
        events_df = pd.DataFrame(
            columns=["date", "ticker", "event", "reason", "shares", "slot", "action"]
        )
    else:
        events_df["date"] = pd.to_datetime(events_df["date"]).dt.normalize()
    events_df.to_parquet(out_dir / "status_events.parquet", index=False)

    fill_log = list(getattr(bt.strategy, "trail_fill_log", []) or [])
    pd.DataFrame(fill_log).to_parquet(out_dir / "trail_fills.parquet", index=False)

    final_eq = float(eq_df["equity"].iloc[-1]) if len(eq_df) else float(job["initial_capital"])
    meta = {
        "policy_id": policy_id,
        "cost_basis": cost_basis,
        "strategy_preset": PRESET_V200,
        "engine": type(bt.strategy).__name__,
        "start": job["start"],
        "end": job["end"],
        "initial_capital": float(job["initial_capital"]),
        "n_days": int(len(eq_df)),
        "first_date": str(eq_df["date"].iloc[0].date()) if len(eq_df) else None,
        "last_date": str(eq_df["date"].iloc[-1].date()) if len(eq_df) else None,
        "final_equity": final_eq,
        "n_fills": int(len(fills_df)),
        "n_status_events": int(len(events_df)),
        "n_trail_fills": int(len(fill_log)),
        "fallback_calls": int(provider.fallback_calls),
        "extend_builds": int(getattr(provider, "extend_builds", 0)),
        "cache_dir": str(job["cache_dir"]),
        "wall_sec": round(wall_sec, 2),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta


def build_jobs(
    *,
    out_root: Path,
    cache_dir: Path,
    start: str,
    end: str,
    policies: List[str],
    cost_bases: List[str],
    data_dir: str = "data",
) -> List[Dict[str, Any]]:
    jobs = []
    runs_dir = out_root / "runs"
    for policy_id in policies:
        for cost_basis in cost_bases:
            jobs.append(
                {
                    "policy_id": policy_id,
                    "cost_basis": cost_basis,
                    "start": start,
                    "end": end,
                    "initial_capital": INITIAL_CAPITAL,
                    "out_dir": str(runs_dir / f"{policy_id}__{cost_basis}"),
                    "data_dir": data_dir,
                    "cache_dir": str(cache_dir),
                }
            )
    return jobs


def _run_complete(out_dir: Path) -> bool:
    req = (
        "equity_curve.parquet",
        "fills.parquet",
        "status_events.parquet",
        "run_meta.json",
    )
    return all((out_dir / name).exists() for name in req)


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Trailing rearm Stage-1 matrix")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--policies", default=",".join(POLICY_IDS))
    parser.add_argument("--cost-bases", default=",".join(COST_BASES))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip jobs whose run artifacts already exist.",
    )
    args = parser.parse_args(argv)

    cache_dir = Path(args.cache_dir)
    if not (cache_dir / "manifest.json").exists():
        raise SystemExit(f"FMS cache manifest missing: {cache_dir}")

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    policies = [p.strip() for p in str(args.policies).split(",") if p.strip()]
    cost_bases = [c.strip() for c in str(args.cost_bases).split(",") if c.strip()]

    print("[trailing_rearm] Loading FX once...")
    fx_usd, fx_jpy, fx_hkd = load_fx_for_fms()
    jobs = build_jobs(
        out_root=out_root,
        cache_dir=cache_dir,
        start=args.start,
        end=args.end,
        policies=policies,
        cost_bases=cost_bases,
        data_dir=args.data_dir,
    )
    skipped: List[Dict[str, Any]] = []
    if args.resume:
        pending = []
        for job in jobs:
            if _run_complete(Path(job["out_dir"])):
                meta = json.loads(
                    (Path(job["out_dir"]) / "run_meta.json").read_text(encoding="utf-8")
                )
                skipped.append(meta)
                print(
                    f"  SKIP {meta['policy_id']:4s} {meta['cost_basis']:8s} "
                    f"(existing artifacts)"
                )
            else:
                pending.append(job)
        jobs = pending
    for job in jobs:
        job["fx_usd"] = fx_usd
        job["fx_jpy"] = fx_jpy
        job["fx_hkd"] = fx_hkd

    print(
        f"[trailing_rearm] Launching {len(jobs)} runs workers={args.workers} "
        f"cache={cache_dir} {args.start}..{args.end}"
    )
    t_all = time.perf_counter()
    results: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for job in jobs:
            meta = _run_one_job(job)
            results.append(meta)
            print(
                f"  DONE {meta['policy_id']:4s} {meta['cost_basis']:8s} "
                f"eq={meta['final_equity']:,.0f} fills={meta['n_fills']} "
                f"{meta['wall_sec']:.1f}s"
            )
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
            fut_map = {pool.submit(_run_one_job, job): job for job in jobs}
            for fut in as_completed(fut_map):
                meta = fut.result()
                results.append(meta)
                print(
                    f"  DONE {meta['policy_id']:4s} {meta['cost_basis']:8s} "
                    f"eq={meta['final_equity']:,.0f} fills={meta['n_fills']} "
                    f"{meta['wall_sec']:.1f}s"
                )

    total_wall = time.perf_counter() - t_all
    all_runs = skipped + results
    manifest = {
        "total_wall_sec": round(total_wall, 2),
        "workers": int(args.workers),
        "cache_dir": str(cache_dir),
        "start": args.start,
        "end": args.end,
        "runs": sorted(all_runs, key=lambda r: (r["policy_id"], r["cost_basis"])),
    }
    (out_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[trailing_rearm] Completed {len(results)} runs in {total_wall:.1f}s.")


if __name__ == "__main__":
    main()
