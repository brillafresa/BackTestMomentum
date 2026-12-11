"""Step 3B: full-portfolio v1.20.0 backtests of 4 FMS formulas x 2 periods (cache replay).

Each run is the unmodified v1.20.0 ``Backtester`` (budgets 300k/200k, exit 1.5, hard -12%,
trailing MED3 -7%, liquidation 200k / 1/20, gate_none, 300M KRW, seeds) with universe +
FMS replayed from ``build_step3b_cache`` output. Only the FMS formula differs.

    python -m research.fms_lab.run_step3b_backtest --workers 4
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from src.data.fx_loader import load_fx_for_fms
from src.data.storage import StorageManager
from src.engine.backtester import Backtester
from src.engine.fms_cache import CachedFmsProvider
from src.engine.monte_carlo import INITIAL_CAPITAL
from src.logic.fms_features import PRODUCTION_FORMULA_ID
from src.logic.fms_lab.formulas_step25 import STEP25_SCALE_K
from src.logic.run_period import RUN_MODE_FIXED, get_data_bounds, resolve_fixed_period
from src.metadata import APP_VERSION
from research.fms_lab.build_step3b_cache import CACHE_DIR, FULL_START
from research.fms_lab.profile_step3b import ALL_FORMULAS, load_master_list

OUT_DIR = Path("logs/fms_lab/step3b_backtest")
OOS_START = pd.Timestamp("2023-01-01")
PERIODS = {"full": FULL_START, "oos": OOS_START}
FORMULA_LABELS = {
    PRODUCTION_FORMULA_ID: "prod_alive_pullback_v5",
    "step25_m4_r3m_r4m_bridge": "M4_r3m_r4m_bridge",
    "step25_s1_invariant_core": "S1_invariant_core",
    "step25_q4_mid_support": "Q4_mid_support",
}


def history_frame(bt: Backtester) -> pd.DataFrame:
    rows = []
    for r in bt.history:
        ev = r.get("events") or {}
        invested = sum(h["invested"] for h in r["holdings"])
        rows.append(
            {
                "date": pd.Timestamp(r["date"]),
                "cash": r["cash"],
                "equity": r["equity"],
                "invested": invested,
                "positions": r["positions"],
                "n_accum": sum(1 for h in r["holdings"] if h["status"] == "ACCUMULATING"),
                "n_liq": sum(1 for h in r["holdings"] if h["status"] == "LIQUIDATING"),
                "benchmark_price": r.get("benchmark_price"),
                "n_new_buys": len(ev.get("new_buys", [])),
                "n_hard_stops": len(ev.get("hard_stops", [])),
                "n_trailing": len(ev.get("trailing_stops", [])),
            }
        )
    return pd.DataFrame(rows)


def holdings_frame(bt: Backtester) -> pd.DataFrame:
    rows = [
        {
            "date": pd.Timestamp(r["date"]),
            "ticker": h["ticker"],
            "shares": h["shares"],
            "avg_price": h["avg_price"],
            "status": h["status"],
            "invested": h["invested"],
        }
        for r in bt.history
        for h in r["holdings"]
    ]
    return pd.DataFrame(rows)


JOB_LOG_SUBDIR = "job_logs"
PROGRESS_RE = re.compile(r"Processing (\d{4}-\d{2}-\d{2})\.\.\.")


def job_log_path(out_dir: str, period_name: str, formula_id: str) -> Path:
    return Path(out_dir) / JOB_LOG_SUBDIR / f"{period_name}_{FORMULA_LABELS[formula_id]}.log"


def run_one(period_name: str, formula_id: str, start: str, end: str, cache_dir: str, out_dir: str) -> Dict:
    # Worker engine logs go to a per-job file only (never the terminal).
    jl = job_log_path(out_dir, period_name, formula_id)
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
    run_dir = Path(out_dir) / period_name / FORMULA_LABELS[formula_id]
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
        simulation_id=f"step3b_{period_name}",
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
        "formula_id": formula_id,
        "formula_label": FORMULA_LABELS[formula_id],
        "k": STEP25_SCALE_K.get(formula_id, 1.0),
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
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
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


def progress_line(out_dir: str, period_name: str, formula_id: str, span) -> str:
    """Last 'Processing <date>' seen in the job log, as a % of the period calendar."""
    label = FORMULA_LABELS[formula_id]
    path = job_log_path(out_dir, period_name, formula_id)
    if not path.exists():
        return f"{period_name}/{label}: starting"
    with path.open("rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - 512_000))
        tail = fh.read().decode("utf-8", errors="ignore")
    matches = PROGRESS_RE.findall(tail)
    if not matches:
        return f"{period_name}/{label}: running (no progress line yet)"
    last = pd.Timestamp(matches[-1])
    s, e = span
    pct = (last - s).days / max(1, (e - s).days) * 100
    return f"{period_name}/{label}: {last:%Y-%m-%d} ({pct:.0f}%)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--progress-sec", type=int, default=300)
    ap.add_argument("--end", default=None)
    ap.add_argument("--cache", default=str(CACHE_DIR))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--periods", nargs="+", default=list(PERIODS))
    ap.add_argument("--formulas", nargs="+", default=list(ALL_FORMULAS))
    ap.add_argument("--log-file", default=str(OUT_DIR / "run_step3b.log"))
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

    periods = resolve_periods(StorageManager("data"), args.end, args.periods)
    jobs: List = [
        (pn, fid, periods[pn]["start"], periods[pn]["end"], args.cache, args.out)
        for pn in args.periods
        for fid in args.formulas
    ]
    log.info("Starting Step 3B backtests (%d jobs, workers=%d): %s", len(jobs), args.workers, json.dumps(periods))
    results = []
    failed = []
    spans = {pn: (pd.Timestamp(periods[pn]["start"]), pd.Timestamp(periods[pn]["end"])) for pn in args.periods}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, *j): j for j in jobs}
        pending = set(futs)
        while pending:
            done, pending = wait(pending, timeout=args.progress_sec, return_when=FIRST_COMPLETED)
            for f in done:
                j = futs[f]
                tag = (j[0], FORMULA_LABELS[j[1]])
                try:
                    m = f.result()
                except Exception as exc:
                    failed.append((tag, repr(exc)))
                    log.error("FAILED %s/%s: %r", tag[0], tag[1], exc)
                    continue
                results.append(m)
                log.info(
                    "done (%d/%d) %s/%s: equity %s fills %d fallback %d %.1fs",
                    len(results), len(jobs), m["period"], m["formula_label"],
                    f"{m['final_equity']:,.0f}", m["n_fills"], m["fallback_calls"], m["wall_sec"],
                )
            if pending:
                for f in sorted(pending, key=lambda x: futs[x][0]):
                    j = futs[f]
                    log.info("progress %s", progress_line(args.out, j[0], j[1], spans[j[0]]))
    if failed:
        raise RuntimeError(f"Step 3B had {len(failed)} failed runs: {failed}")
    (Path(args.out) / "runs_index.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
