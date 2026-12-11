"""Step 5: trailing + intraday HS guard matrix on N2 baseline (prod cache replay).

Uses ``logs/fms_lab/step3b_backtest/cache/`` alive_pullback_v5 only — no rebuild.
Shared N2 base: 900k/600k, max_positions=25, force_liq_on_cap=True,
hard_stop_mode=daily_close_next_open, intraday_hard_stop_guard_pct=0.20.

    python -m research.fms_lab.run_step5_trailing_guard --workers 4
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.data.fx_loader import load_fx_for_fms
from src.data.storage import StorageManager
from src.engine.backtester import Backtester
from src.engine.fms_cache import CachedFmsProvider
from src.engine.monte_carlo import INITIAL_CAPITAL
from src.logic.fms_features import PRODUCTION_FORMULA_ID
from src.logic.run_period import RUN_MODE_FIXED, get_data_bounds, resolve_fixed_period
from src.logic.strategy import StrategyEngine
from src.metadata import APP_VERSION
from research.fms_lab.build_step3b_cache import CACHE_DIR, FULL_START
from research.fms_lab.profile_step3b import load_master_list
from research.fms_lab.run_step3b_backtest import history_frame, holdings_frame

OUT_DIR = Path("logs/fms_lab/step5_trailing_guard")
OOS_START = pd.Timestamp("2023-01-01")
PERIODS = {"full": FULL_START, "oos": OOS_START}
JOB_LOG_SUBDIR = "job_logs"
PROGRESS_RE = re.compile(r"Processing (\d{4}-\d{2}-\d{2})\.\.\.")

# N2 baseline knobs shared by every Step 5 experiment.
_N2 = {
    "formula_id": PRODUCTION_FORMULA_ID,
    "accum_high_krw": 900_000.0,
    "accum_mid_krw": 600_000.0,
    "max_positions": 25,
    "hard_stop_mode": StrategyEngine.HARD_STOP_DAILY_CLOSE_NEXT_OPEN,
    "force_liq_on_cap": True,
    "intraday_hard_stop_guard_pct": 0.20,
}

EXPERIMENTS: List[Dict] = [
    {
        "id": "S5_1_hs_guard20",
        **_N2,
        "trailing_stop_mode": StrategyEngine.TRAILING_STOP_INTRADAY_LOW,
        "trailing_intraday_guard_pct": None,
        "trail_activation_pct": 0.07,
        "trail_drop_pct": 0.07,
    },
    {
        "id": "S5_2_ts7_open",
        **_N2,
        "trailing_stop_mode": StrategyEngine.TRAILING_STOP_DAILY_CLOSE_NEXT_OPEN,
        "trailing_intraday_guard_pct": None,
        "trail_activation_pct": 0.07,
        "trail_drop_pct": 0.07,
    },
    {
        "id": "S5_3_ts10_open",
        **_N2,
        "trailing_stop_mode": StrategyEngine.TRAILING_STOP_DAILY_CLOSE_NEXT_OPEN,
        "trailing_intraday_guard_pct": None,
        "trail_activation_pct": 0.10,
        "trail_drop_pct": 0.10,
    },
    {
        "id": "S5_4_ts12_open",
        **_N2,
        "trailing_stop_mode": StrategyEngine.TRAILING_STOP_DAILY_CLOSE_NEXT_OPEN,
        "trailing_intraday_guard_pct": None,
        "trail_activation_pct": 0.12,
        "trail_drop_pct": 0.12,
    },
    {
        "id": "S5_5_ts10_low",
        **_N2,
        "trailing_stop_mode": StrategyEngine.TRAILING_STOP_INTRADAY_LOW,
        "trailing_intraday_guard_pct": None,
        "trail_activation_pct": 0.10,
        "trail_drop_pct": 0.10,
    },
    {
        "id": "S5_6_ts7_open_g10",
        **_N2,
        "trailing_stop_mode": StrategyEngine.TRAILING_STOP_DAILY_CLOSE_NEXT_OPEN,
        "trailing_intraday_guard_pct": 0.10,
        "trail_activation_pct": 0.07,
        "trail_drop_pct": 0.07,
    },
]
EXP_BY_ID = {e["id"]: e for e in EXPERIMENTS}


def job_log_path(out_dir: str, period_name: str, exp_id: str) -> Path:
    return Path(out_dir) / JOB_LOG_SUBDIR / f"{period_name}_{exp_id}.log"


def progress_line(out_dir: str, period_name: str, exp_id: str, span) -> str:
    path = job_log_path(out_dir, period_name, exp_id)
    if not path.exists():
        return f"{period_name}/{exp_id}: starting"
    with path.open("rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - 512_000))
        tail = fh.read().decode("utf-8", errors="ignore")
    matches = PROGRESS_RE.findall(tail)
    if not matches:
        return f"{period_name}/{exp_id}: running (no progress line yet)"
    last = pd.Timestamp(matches[-1])
    s, e = span
    pct = (last - s).days / max(1, (e - s).days) * 100
    return f"{period_name}/{exp_id}: {last:%Y-%m-%d} ({pct:.0f}%)"


def run_one(
    period_name: str,
    exp_id: str,
    start: str,
    end: str,
    cache_dir: str,
    out_dir: str,
) -> Dict:
    exp = EXP_BY_ID[exp_id]
    formula_id = exp["formula_id"]
    jl = job_log_path(out_dir, period_name, exp_id)
    jl.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(jl, mode="w", encoding="utf-8")],
        force=True,
    )
    t0 = time.perf_counter()
    storage = StorageManager("data")
    master = load_master_list(storage)
    fx = load_fx_for_fms()
    run_dir = Path(out_dir) / period_name / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)
    provider = CachedFmsProvider(
        Path(cache_dir),
        formula_id,
        start=pd.Timestamp(start),
        end=pd.Timestamp(end),
        data_dir="data",
        master_list=master,
        fx_usdkrw=fx[0],
        fx_jpykrw=fx[1],
        fx_hkdkrw=fx[2],
    )
    bt = Backtester(
        pd.Timestamp(start),
        pd.Timestamp(end),
        initial_capital=INITIAL_CAPITAL,
        storage=storage,
        benchmark_data=storage.load_data("VOO"),
        simulation_id=f"step5_{period_name}",
        run_id=1,
        fx_usdkrw=fx[0],
        fx_jpykrw=fx[1],
        fx_hkdkrw=fx[2],
        fms_formula_id=None if formula_id == PRODUCTION_FORMULA_ID else formula_id,
        fms_provider=provider,
        write_snapshots=False,
        write_state=False,
        run_meta={"run_mode": RUN_MODE_FIXED},
        log_dir=str(run_dir / "engine_logs"),
        accum_high_krw=exp["accum_high_krw"],
        accum_mid_krw=exp["accum_mid_krw"],
        max_positions=exp["max_positions"],
        hard_stop_mode=exp["hard_stop_mode"],
        force_liq_on_cap=exp["force_liq_on_cap"],
        intraday_hard_stop_guard_pct=exp["intraday_hard_stop_guard_pct"],
        trailing_stop_mode=exp["trailing_stop_mode"],
        trailing_intraday_guard_pct=exp["trailing_intraday_guard_pct"],
        trail_activation_pct=exp["trail_activation_pct"],
        trail_drop_pct=exp["trail_drop_pct"],
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(master)
    bt.run()
    history_frame(bt).to_csv(run_dir / "history.csv", index=False)
    holdings_frame(bt).to_parquet(run_dir / "holdings.parquet", index=False)
    pd.DataFrame(bt.fills).to_csv(run_dir / "fills.csv", index=False)
    pd.DataFrame(bt.status_events).to_csv(run_dir / "status_events.csv", index=False)
    manifest = {
        "period": period_name,
        "exp_id": exp_id,
        "formula_id": formula_id,
        "accum_high_krw": exp["accum_high_krw"],
        "accum_mid_krw": exp["accum_mid_krw"],
        "max_positions": exp["max_positions"],
        "hard_stop_mode": exp["hard_stop_mode"],
        "force_liq_on_cap": exp["force_liq_on_cap"],
        "intraday_hard_stop_guard_pct": exp["intraday_hard_stop_guard_pct"],
        "trailing_stop_mode": exp["trailing_stop_mode"],
        "trailing_intraday_guard_pct": exp["trailing_intraday_guard_pct"],
        "trail_activation_pct": exp["trail_activation_pct"],
        "trail_drop_pct": exp["trail_drop_pct"],
        "start": start,
        "end": end,
        "initial_capital": INITIAL_CAPITAL,
        "app_version": APP_VERSION,
        "fms_meta": bt._fms_meta,
        "entry_gate": bt.entry_gate.gate_id,
        "master_list_size": len(master),
        "cache_manifest": provider.manifest,
        "fallback_calls": provider.fallback_calls,
        "n_days": len(bt.history),
        "n_fills": len(bt.fills),
        "final_equity": bt.history[-1]["equity"],
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return manifest


def resolve_periods(
    storage: StorageManager, end: Optional[str], names: Sequence[str] = tuple(PERIODS)
) -> Dict[str, Dict[str, str]]:
    bounds = get_data_bounds(storage)
    end_ts = pd.Timestamp(end) if end else pd.Timestamp(bounds.last)
    out = {}
    for name in names:
        p = resolve_fixed_period(PERIODS[name], end=end_ts, bounds=bounds)
        out[name] = {"start": f"{p.start:%Y-%m-%d}", "end": f"{p.end:%Y-%m-%d}"}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--progress-sec", type=int, default=300)
    ap.add_argument("--end", default=None)
    ap.add_argument("--cache", default=str(CACHE_DIR))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--periods", nargs="+", default=list(PERIODS))
    ap.add_argument("--experiments", nargs="+", default=[e["id"] for e in EXPERIMENTS])
    ap.add_argument("--log-file", default=str(OUT_DIR / "run_step5.log"))
    args = ap.parse_args(argv)
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if args.log_file:
        lp = Path(args.log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(lp, mode="a", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )
    log = logging.getLogger(__name__)

    unknown = [x for x in args.experiments if x not in EXP_BY_ID]
    if unknown:
        raise SystemExit(f"unknown experiments: {unknown}")

    periods = resolve_periods(StorageManager("data"), args.end, args.periods)
    jobs: List[Tuple] = [
        (pn, eid, periods[pn]["start"], periods[pn]["end"], args.cache, args.out)
        for pn in args.periods
        for eid in args.experiments
    ]
    spans = {
        pn: (pd.Timestamp(periods[pn]["start"]), pd.Timestamp(periods[pn]["end"]))
        for pn in args.periods
    }
    log.info(
        "Starting Step 5 trailing/guard (%d jobs, workers=%d): %s",
        len(jobs),
        args.workers,
        json.dumps(periods),
    )
    results = []
    failed = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, *j): j for j in jobs}
        pending = set(futs)
        while pending:
            done, pending = wait(pending, timeout=args.progress_sec, return_when=FIRST_COMPLETED)
            for f in done:
                j = futs[f]
                tag = (j[0], j[1])
                try:
                    m = f.result()
                except Exception as exc:
                    failed.append((tag, repr(exc)))
                    log.error("FAILED %s/%s: %r", tag[0], tag[1], exc)
                    continue
                results.append(m)
                log.info(
                    "done (%d/%d) %s/%s: equity %s fills %d trail=%s act/drop=%.2f/%.2f %.1fs",
                    len(results),
                    len(jobs),
                    m["period"],
                    m["exp_id"],
                    f"{m['final_equity']:,.0f}",
                    m["n_fills"],
                    m["trailing_stop_mode"],
                    m["trail_activation_pct"],
                    m["trail_drop_pct"],
                    m["wall_sec"],
                )
            if pending:
                for f in sorted(pending, key=lambda x: (futs[x][0], futs[x][1])):
                    j = futs[f]
                    log.info("progress %s", progress_line(args.out, j[0], j[1], spans[j[0]]))
    if failed:
        raise RuntimeError(f"Step 5 had {len(failed)} failed runs: {failed}")
    (Path(args.out) / "runs_index.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
