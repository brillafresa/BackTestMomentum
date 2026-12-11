"""Stage 3: US 1st-stage prefilter removal / relaxation matrix (v1.24.0 baseline, workers=4).

Compares 6 experiments x 2 periods (full: 2018-01-01..2026-12-07, ytd2026: 2026-01-01..2026-12-07)
with ``ProcessPoolExecutor(max_workers=4)``, queueing all ``full`` jobs first to minimize tail idle.

All workers access ``data/`` and FMS caches strictly read-only (``auto_build=False``) and write
to isolated directories under ``logs/fms_lab/stage3_prefilter/{period}/{exp_id}/``.

    python -m research.fms_lab.run_stage3_prefilter --workers 4
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from research.fms_lab.build_stage3_prefilter_cache import (
    STAGE3_CACHE_DIR,
    STAGE3_EXTRA_COLUMNS,
    STAGE3_OUT_DIR,
    UNIVERSE_PROD_DIR,
    UNIVERSE_RELAXED_DIR,
)
from research.fms_lab.build_step3b_cache import CACHE_DIR as BASE_CACHE_DIR
from research.fms_lab.build_step3b_cache import FULL_START
from research.fms_lab.profile_step3b import load_master_list
from research.fms_lab.run_step3b_backtest import history_frame, holdings_frame
from src.data.fx_loader import load_fx_for_fms
from src.data.storage import StorageManager
from src.engine.backtester import Backtester
from src.engine.fms_cache import UNIVERSE_DIR, CachedFmsProvider
from src.engine.monte_carlo import INITIAL_CAPITAL
from src.logic.entry_gate import GATE_NONE, GATE_VOL_CAP, EntryGateConfig
from src.logic.fms_features import PRODUCTION_FORMULA_ID
from src.logic.fms_lab.formulas_step25 import STEP25_Q4
from src.logic.run_period import RUN_MODE_FIXED, get_data_bounds, resolve_fixed_period
from src.metadata import APP_VERSION

YTD2026_START = pd.Timestamp("2026-01-01")
PERIODS: Dict[str, pd.Timestamp] = {
    "full": FULL_START,
    "ytd2026": YTD2026_START,
}
JOB_LOG_SUBDIR = "job_logs"
PROGRESS_RE = re.compile(r"Processing (\d{4}-\d{2}-\d{2})\.\.\.")

# 6 Stage-3 experiments on top of v1.24.0 production defaults (unify_out_no_rescue=True, N2)
EXPERIMENTS: List[Dict[str, Any]] = [
    {
        "id": "Base_v124",
        "cache_kind": "pure",
        "universe_subdir": UNIVERSE_PROD_DIR,
        "formula_id": PRODUCTION_FORMULA_ID,
        "entry_gate_id": GATE_NONE,
        "entry_gate_params": {},
        "extra_columns": (),
        "intraday_hard_stop_guard_pct": None,
        "desc": "v1.24.0 prod baseline + current US 1st-stage prefilter (fresh cache parity)",
    },
    {
        "id": "NoPrefilter_Pure",
        "cache_kind": "pure",
        "universe_subdir": UNIVERSE_DIR,
        "formula_id": PRODUCTION_FORMULA_ID,
        "entry_gate_id": GATE_NONE,
        "entry_gate_params": {},
        "extra_columns": (),
        "intraday_hard_stop_guard_pct": None,
        "desc": "US trend prefilters removed (keep Close>=$10, AvgVol63>=300k, bars>=63, L&I)",
    },
    {
        "id": "NoPrefilter_Relaxed",
        "cache_kind": "pure",
        "universe_subdir": UNIVERSE_RELAXED_DIR,
        "formula_id": PRODUCTION_FORMULA_ID,
        "entry_gate_id": GATE_NONE,
        "entry_gate_params": {},
        "extra_columns": (),
        "intraday_hard_stop_guard_pct": None,
        "desc": "US long-lag removed (drop SMA200/Perf_H/200d; keep Perf_Q>0 & SMA50)",
    },
    {
        "id": "NoPrefilter_EntryGate",
        "cache_kind": "pure",
        "universe_subdir": UNIVERSE_DIR,
        "formula_id": PRODUCTION_FORMULA_ID,
        "entry_gate_id": GATE_VOL_CAP,
        "entry_gate_params": {"max_vol20": 0.45},
        "extra_columns": STAGE3_EXTRA_COLUMNS,
        "intraday_hard_stop_guard_pct": None,
        "desc": "NoPrefilter_Pure + EQ Gate C winner gate_vol_cap (max_vol20=0.45)",
    },
    {
        "id": "NoPrefilter_IntradayGuard",
        "cache_kind": "pure",
        "universe_subdir": UNIVERSE_DIR,
        "formula_id": PRODUCTION_FORMULA_ID,
        "entry_gate_id": GATE_NONE,
        "entry_gate_params": {},
        "extra_columns": (),
        "intraday_hard_stop_guard_pct": 0.20,
        "desc": "NoPrefilter_Pure + Step 5 intraday hard-stop guard (-20%)",
    },
    {
        "id": "NoPrefilter_AltFMS",
        "cache_kind": "pure",
        "universe_subdir": UNIVERSE_DIR,
        "formula_id": STEP25_Q4,
        "entry_gate_id": GATE_NONE,
        "entry_gate_params": {},
        "extra_columns": (),
        "intraday_hard_stop_guard_pct": None,
        "desc": "NoPrefilter_Pure + Step 3B top-Calmar alt FMS (step25_q4_mid_support)",
    },
]

# Clean core-4 re-verification matrix (single clean cache_pure, workers=4)
CORE4_OUT_DIR = STAGE3_OUT_DIR / "clean_core4"
CORE4_EXPERIMENTS: List[Dict[str, Any]] = [
    {
        "id": "Legacy_v123",
        "cache_kind": "pure",
        "universe_subdir": UNIVERSE_PROD_DIR,
        "formula_id": PRODUCTION_FORMULA_ID,
        "entry_gate_id": GATE_NONE,
        "entry_gate_params": {},
        "extra_columns": (),
        "intraday_hard_stop_guard_pct": None,
        "unify_out_no_rescue": False,
        "desc": "v1.23 legacy baseline (unify_out_no_rescue=False) + current US 1st-stage prefilter",
    },
    {
        "id": "Prod_v124",
        "cache_kind": "pure",
        "universe_subdir": UNIVERSE_PROD_DIR,
        "formula_id": PRODUCTION_FORMULA_ID,
        "entry_gate_id": GATE_NONE,
        "entry_gate_params": {},
        "extra_columns": (),
        "intraday_hard_stop_guard_pct": None,
        "unify_out_no_rescue": True,
        "desc": "v1.24.0 prod baseline (unify_out_no_rescue=True) + current US 1st-stage prefilter",
    },
    {
        "id": "NoPrefilter_Pure",
        "cache_kind": "pure",
        "universe_subdir": UNIVERSE_DIR,
        "formula_id": PRODUCTION_FORMULA_ID,
        "entry_gate_id": GATE_NONE,
        "entry_gate_params": {},
        "extra_columns": (),
        "intraday_hard_stop_guard_pct": None,
        "unify_out_no_rescue": True,
        "desc": "US trend prefilters removed (keep Close>=$10, AvgVol63>=300k, bars>=63, L&I)",
    },
    {
        "id": "NoPrefilter_Relaxed",
        "cache_kind": "pure",
        "universe_subdir": UNIVERSE_RELAXED_DIR,
        "formula_id": PRODUCTION_FORMULA_ID,
        "entry_gate_id": GATE_NONE,
        "entry_gate_params": {},
        "extra_columns": (),
        "intraday_hard_stop_guard_pct": None,
        "unify_out_no_rescue": True,
        "desc": "US long-lag removed (drop SMA200/Perf_H/200d; keep Perf_Q>0 & SMA50)",
    },
]
EXP_BY_ID: Dict[str, Dict[str, Any]] = {
    **{e["id"]: e for e in EXPERIMENTS},
    **{e["id"]: e for e in CORE4_EXPERIMENTS},
}


def _is_us_ticker(sym: str) -> bool:
    u = str(sym).upper().strip()
    return not u.endswith((".KS", ".KQ", ".HK", ".T"))


def compute_universe_stats(
    provider: CachedFmsProvider, start: pd.Timestamp, end: pd.Timestamp
) -> Dict[str, float]:
    """Summarize daily 1st-stage universe counts (total & US-only) over ``start..end``."""
    dates = pd.bdate_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize())
    tot_counts: List[int] = []
    us_counts: List[int] = []
    for d in dates:
        u = provider._universe.get(d, [])
        tot_counts.append(len(u))
        us_counts.append(sum(1 for t in u if _is_us_ticker(t)))
    if not tot_counts:
        return {}
    t_arr = np.array(tot_counts, dtype=float)
    u_arr = np.array(us_counts, dtype=float)
    return {
        "n_days": int(len(tot_counts)),
        "avg_total": round(float(t_arr.mean()), 1),
        "med_total": round(float(np.median(t_arr)), 1),
        "max_total": int(t_arr.max()),
        "min_total": int(t_arr.min()),
        "avg_us": round(float(u_arr.mean()), 1),
        "med_us": round(float(np.median(u_arr)), 1),
        "max_us": int(u_arr.max()),
        "min_us": int(u_arr.min()),
    }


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
    base_cache_dir: str,
    pure_cache_dir: str,
    out_dir: str,
) -> Dict[str, Any]:
    exp = EXP_BY_ID[exp_id]
    formula_id = exp["formula_id"]
    cache_dir = Path(base_cache_dir if exp["cache_kind"] == "base" else pure_cache_dir)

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

    # Read-only cache access inside workers (auto_build=False prevents lock/race)
    provider = CachedFmsProvider(
        cache_dir,
        formula_id,
        start=pd.Timestamp(start),
        end=pd.Timestamp(end),
        universe_subdir=exp["universe_subdir"],
        extra_columns=exp["extra_columns"],
        auto_build=False,
    )
    uni_stats = compute_universe_stats(provider, pd.Timestamp(start), pd.Timestamp(end))

    entry_gate = EntryGateConfig(
        gate_id=exp["entry_gate_id"],
        params=dict(exp["entry_gate_params"]),
    )
    unify_out = exp.get("unify_out_no_rescue", True)
    bt = Backtester(
        pd.Timestamp(start),
        pd.Timestamp(end),
        initial_capital=INITIAL_CAPITAL,
        storage=storage,
        benchmark_data=storage.load_data("VOO"),
        simulation_id=f"stage3_{period_name}",
        run_id=1,
        fx_usdkrw=fx[0],
        fx_jpykrw=fx[1],
        fx_hkdkrw=fx[2],
        fms_formula_id=None if formula_id == PRODUCTION_FORMULA_ID else formula_id,
        entry_gate=entry_gate,
        fms_provider=provider,
        write_snapshots=False,
        write_state=False,
        run_meta={"run_mode": RUN_MODE_FIXED},
        log_dir=str(run_dir / "engine_logs"),
        intraday_hard_stop_guard_pct=exp["intraday_hard_stop_guard_pct"],
        unify_out_no_rescue=unify_out,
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
        "desc": exp["desc"],
        "cache_dir": str(cache_dir),
        "universe_subdir": exp["universe_subdir"],
        "formula_id": formula_id,
        "entry_gate_id": entry_gate.gate_id,
        "entry_gate_params": dict(entry_gate.params),
        "intraday_hard_stop_guard_pct": exp["intraday_hard_stop_guard_pct"],
        "unify_out_no_rescue": unify_out,
        "start": start,
        "end": end,
        "initial_capital": INITIAL_CAPITAL,
        "app_version": APP_VERSION,
        "fms_meta": bt._fms_meta,
        "master_list_size": len(master),
        "universe_stats": uni_stats,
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
    out: Dict[str, Dict[str, str]] = {}
    for name in names:
        p = resolve_fixed_period(PERIODS[name], end=end_ts, bounds=bounds)
        out[name] = {"start": f"{p.start:%Y-%m-%d}", "end": f"{p.end:%Y-%m-%d}"}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["stage3", "core4"], default="stage3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--progress-sec", type=int, default=180)
    ap.add_argument("--end", default=None)
    ap.add_argument("--base-cache", default=str(BASE_CACHE_DIR))
    ap.add_argument("--pure-cache", default=str(STAGE3_CACHE_DIR))
    ap.add_argument("--out", default=None)
    ap.add_argument("--periods", nargs="+", default=["full", "ytd2026"])
    ap.add_argument("--experiments", nargs="+", default=None)
    ap.add_argument("--log-file", default=None)
    args = ap.parse_args(argv)

    default_out = CORE4_OUT_DIR if args.profile == "core4" else STAGE3_OUT_DIR
    if args.out is None:
        args.out = str(default_out)
    if args.experiments is None:
        args.experiments = (
            [e["id"] for e in CORE4_EXPERIMENTS]
            if args.profile == "core4"
            else [e["id"] for e in EXPERIMENTS]
        )
    if args.log_file is None:
        args.log_file = str(Path(args.out) / f"run_{args.profile}.log")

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
    # Queue longest period ('full') first to minimize worker tail idle time.
    period_order = sorted(
        args.periods,
        key=lambda pn: (
            pd.Timestamp(periods[pn]["end"]) - pd.Timestamp(periods[pn]["start"])
        ).days,
        reverse=True,
    )
    jobs: List[Tuple] = [
        (
            pn,
            eid,
            periods[pn]["start"],
            periods[pn]["end"],
            args.base_cache,
            args.pure_cache,
            args.out,
        )
        for pn in period_order
        for eid in args.experiments
    ]
    spans = {
        pn: (pd.Timestamp(periods[pn]["start"]), pd.Timestamp(periods[pn]["end"]))
        for pn in args.periods
    }
    log.info(
        "Starting Stage 3 prefilter batch (%d jobs, workers=%d, order=%s): %s",
        len(jobs),
        args.workers,
        period_order,
        json.dumps(periods),
    )

    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    failed: List[Tuple[Tuple[str, str], str]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, *j): j for j in jobs}
        pending = set(futs)
        while pending:
            done, pending = wait(
                pending, timeout=args.progress_sec, return_when=FIRST_COMPLETED
            )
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
                    "done (%d/%d) %s/%s: equity %s fills %d avg_us %.0f fb %d %.1fs | wall %.0fs",
                    len(results),
                    len(jobs),
                    m["period"],
                    m["exp_id"],
                    f"{m['final_equity']:,.0f}",
                    m["n_fills"],
                    m.get("universe_stats", {}).get("avg_us", 0.0),
                    m["fallback_calls"],
                    m["wall_sec"],
                    time.perf_counter() - t0,
                )
            if pending:
                for f in sorted(pending, key=lambda x: (futs[x][0], futs[x][1])):
                    j = futs[f]
                    log.info("progress %s", progress_line(args.out, j[0], j[1], spans[j[0]]))

    if failed:
        raise RuntimeError(f"Stage 3 batch had {len(failed)} failed runs: {failed}")

    (Path(args.out) / "runs_index.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    log.info("Stage 3 batch complete (%d runs) in %.1fs", len(results), time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
