"""Parallel 6-run Final Gate backtest runner (v113_patched vs v125_prod).

Usage:
    python -m research.final_gate.run_final_gate --workers 4

Runs 3 tests x 2 strategies = 6 isolated runs on repaired ``data/`` and
``logs/fms_lab/stage3_prefilter/cache_pure`` (``universe_prod``), saving
all artifacts strictly under ``logs/final_gate_v113_vs_v125/runs/``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import pandas as pd

from research.final_gate.strategy_v113 import (
    StrategyEngineV113,
    V113Minus999FmsProvider,
    V113_ENTRY_GATE,
)
from src.data.fx_loader import load_fx_for_fms
from src.data.storage import StorageManager
from src.engine.backtester import Backtester
from src.engine.fms_cache import CachedFmsProvider
from src.logic.fms_features import PRODUCTION_FORMULA_ID

DEFAULT_DATA_DIR = "data"
DEFAULT_CACHE_DIR = Path("logs/fms_lab/stage3_prefilter/cache_pure")
DEFAULT_OUT_ROOT = Path("logs/final_gate_v113_vs_v125")
DEFAULT_SNAPSHOT_PATH = "config/initial_snapshot_20260101.json.bak"

TESTS: Dict[str, Dict[str, Any]] = {
    "full": {
        "label": "Test 1: Full Period (2018-01-01 ~ 2026-12-07, 300M)",
        "start": "2018-01-01",
        "end": "2026-12-07",
        "initial_capital": 300_000_000.0,
        "initial_snapshot_path": None,
    },
    "ytd2026_clean": {
        "label": "Test 2: 2026 YTD Clean (2026-01-01 ~ 2026-12-07, 300M)",
        "start": "2026-01-01",
        "end": "2026-12-07",
        "initial_capital": 300_000_000.0,
        "initial_snapshot_path": None,
    },
    "ytd2026_snapshot": {
        "label": "Test 3: 2026 YTD Real Snapshot (2026-01-01 ~ 2026-12-07, 70 pos)",
        "start": "2026-01-01",
        "end": "2026-12-07",
        "initial_capital": 300_000_000.0,  # overridden by snapshot JSON
        "initial_snapshot_path": DEFAULT_SNAPSHOT_PATH,
    },
}

STRATEGIES: Tuple[str, str] = ("v125_prod", "v113_patched")


def _extract_equity_curve(history: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for h in history:
        eq = float(h.get("equity", 0.0))
        cash = float(h.get("cash", 0.0))
        holdings = h.get("holdings") or []
        n_in = sum(1 for x in holdings if x.get("status") == "ACCUMULATING")
        n_out = sum(1 for x in holdings if x.get("status") == "LIQUIDATING")
        ev = h.get("events") or {}
        rows.append(
            {
                "date": pd.Timestamp(h["date"]).normalize(),
                "equity": eq,
                "cash": cash,
                "invested_krw": eq - cash,
                "cash_pct": (cash / eq) if eq > 0 else 0.0,
                "n_holdings": len(holdings),
                "n_in": n_in,
                "n_out_selling": n_out,
                "n_hard_stops": len(ev.get("hard_stops") or []),
                "n_trailing_stops": len(ev.get("trailing_stops") or []),
            }
        )
    return pd.DataFrame(rows)


def _run_one_job(job: Dict[str, Any]) -> Dict[str, Any]:
    # Quiet per-day INFO chatter inside workers
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("src.engine.backtester").setLevel(logging.WARNING)
    logging.getLogger("src.engine.fms_cache").setLevel(logging.WARNING)
    logging.getLogger("src.logic.initial_snapshot").setLevel(logging.WARNING)

    test_id: str = job["test_id"]
    strategy_id: str = job["strategy_id"]
    start_ts = pd.Timestamp(job["start"])
    end_ts = pd.Timestamp(job["end"])
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    storage = StorageManager(data_dir=job["data_dir"])
    fx_usd = job["fx_usd"]
    fx_jpy = job["fx_jpy"]
    fx_hkd = job["fx_hkd"]

    base_provider = CachedFmsProvider(
        cache_dir=Path(job["cache_dir"]),
        formula_id=PRODUCTION_FORMULA_ID,
        start=start_ts,
        end=end_ts,
        universe_subdir="universe_prod",
        extra_columns=("Vol20_Ann",),
    )

    if strategy_id == "v113_patched":
        provider = V113Minus999FmsProvider(base_provider)
        entry_gate = V113_ENTRY_GATE
    elif strategy_id == "v125_prod":
        provider = base_provider
        entry_gate = None
    else:
        raise ValueError(f"Unknown strategy_id: {strategy_id}")

    bt_kwargs: Dict[str, Any] = {
        "start_date": start_ts,
        "end_date": end_ts,
        "initial_capital": float(job["initial_capital"]),
        "storage": storage,
        "simulation_id": f"final_gate_{test_id}_{strategy_id}",
        "run_id": 1,
        "fx_usdkrw": fx_usd,
        "fx_jpykrw": fx_jpy,
        "fx_hkdkrw": fx_hkd,
        "seed_symbols": [],
        "fms_formula_id": PRODUCTION_FORMULA_ID,
        "entry_gate": entry_gate,
        "write_snapshots": False,
        "write_state": False,
        "fms_provider": provider,
        "log_dir": str(out_dir / "bt_logs"),
        "initial_snapshot_path": job["initial_snapshot_path"],
    }

    bt = Backtester(**bt_kwargs, strategy_preset="legacy_v125")
    if strategy_id == "v113_patched":
        bt.strategy = StrategyEngineV113(entry_gate=V113_ENTRY_GATE)

    init_cash = float(bt.cash)
    init_cap = float(bt.initial_capital)
    init_pos_count = len(bt.positions)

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

    final_eq = float(eq_df["equity"].iloc[-1]) if len(eq_df) else init_cap
    tot_ret = ((final_eq / init_cap) - 1.0) * 100.0 if init_cap > 0 else 0.0

    meta = {
        "test_id": test_id,
        "test_label": TESTS[test_id]["label"],
        "strategy_id": strategy_id,
        "start": job["start"],
        "end": job["end"],
        "initial_capital": init_cap,
        "initial_cash_krw": init_cash,
        "initial_holdings_count": init_pos_count,
        "initial_snapshot_path": job["initial_snapshot_path"],
        "n_days": int(len(eq_df)),
        "first_date": str(eq_df["date"].iloc[0].date()) if len(eq_df) else None,
        "last_date": str(eq_df["date"].iloc[-1].date()) if len(eq_df) else None,
        "final_equity": final_eq,
        "total_return_pct": tot_ret,
        "n_fills": int(len(fills_df)),
        "n_status_events": int(len(events_df)),
        "fallback_calls": int(provider.fallback_calls),
        "wall_sec": round(wall_sec, 2),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta


def build_jobs(
    *,
    out_root: Path = DEFAULT_OUT_ROOT,
    data_dir: str = DEFAULT_DATA_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> List[Dict[str, Any]]:
    # Submit longest jobs (full) first for balanced 4-worker scheduling
    order = [
        ("full", "v125_prod"),
        ("full", "v113_patched"),
        ("ytd2026_snapshot", "v125_prod"),
        ("ytd2026_snapshot", "v113_patched"),
        ("ytd2026_clean", "v125_prod"),
        ("ytd2026_clean", "v113_patched"),
    ]
    jobs = []
    for test_id, strategy_id in order:
        cfg = TESTS[test_id]
        jobs.append(
            {
                "test_id": test_id,
                "strategy_id": strategy_id,
                "start": cfg["start"],
                "end": cfg["end"],
                "initial_capital": cfg["initial_capital"],
                "initial_snapshot_path": cfg["initial_snapshot_path"],
                "data_dir": data_dir,
                "cache_dir": str(cache_dir),
                "out_dir": str(out_root / "runs" / f"{test_id}__{strategy_id}"),
            }
        )
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Final Gate 6-run backtest sweep.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    fx_usd, fx_jpy, fx_hkd = load_fx_for_fms()
    fx_df = pd.DataFrame(
        {"USDKRW": fx_usd, "JPYKRW": fx_jpy, "HKDKRW": fx_hkd}
    )
    fx_df.index.name = "date"
    fx_df.to_parquet(args.out_root / "fx_series.parquet")

    jobs = build_jobs(
        out_root=args.out_root, data_dir=args.data_dir, cache_dir=args.cache_dir
    )
    for j in jobs:
        j["fx_usd"] = fx_usd
        j["fx_jpy"] = fx_jpy
        j["fx_hkd"] = fx_hkd
    t_all = time.perf_counter()
    results: List[Dict[str, Any]] = []

    print(
        f"[Final Gate] Launching {len(jobs)} runs with workers={args.workers} -> {args.out_root}",
        flush=True,
    )
    if args.workers <= 1:
        for job in jobs:
            res = _run_one_job(job)
            results.append(res)
            print(
                f"  DONE {res['test_id']:17s} | {res['strategy_id']:12s} | "
                f"Ret={res['total_return_pct']:+7.2f}% | fills={res['n_fills']:5d} | "
                f"fb={res['fallback_calls']:3d} | {res['wall_sec']:.1f}s",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_run_one_job, j): j for j in jobs}
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                print(
                    f"  DONE {res['test_id']:17s} | {res['strategy_id']:12s} | "
                    f"Ret={res['total_return_pct']:+7.2f}% | fills={res['n_fills']:5d} | "
                    f"fb={res['fallback_calls']:3d} | {res['wall_sec']:.1f}s",
                    flush=True,
                )

    results.sort(key=lambda r: (r["test_id"], r["strategy_id"]))
    manifest = {
        "wall_sec": round(time.perf_counter() - t_all, 2),
        "workers": args.workers,
        "runs": results,
    }
    (args.out_root / "runs_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[Final Gate] All {len(results)} runs finished in {manifest['wall_sec']:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
