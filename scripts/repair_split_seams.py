"""Scan and repair split-seam / adjustment corruption and stale active Parquets in ``data/``.

Detects:
  1. Split/reverse-split seam discontinuities on known incremental boundary dates
     (``2025-12-15``, ``2026-03-30``, +-1 bday) with ``|1d ret| > 50%``.
  2. Recent-era (``2025-11-01`` onward) extreme single-day jumps (``> +100%`` or ``< -55%``).
  3. Full-history (``2017-01-01`` onward) ``Adj Close / Close`` ratio discontinuities
     (``> 10%`` 1-day shift) or extreme split-like jumps (``> +300%`` or ``< -75%``).
  4. Master-list US/KR tickers stuck in stale windows (``2025-11-01 .. 2026-04-30``)
     to distinguish genuinely delisted names from skipped/stale active names.

Repairs candidates in parallel (``workers=4`` default) by re-fetching full history
from ``min(old_min_date, 2015-12-14)`` through ``end_date`` (default ``2026-12-07``)
and atomically replacing each Parquet file.

Usage::

    python scripts/repair_split_seams.py --dry-run --workers 4
    python scripts/repair_split_seams.py --workers 4
    python scripts/repair_split_seams.py --verify-only --workers 4
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.fms_lab.profile_step3b import load_master_list
from src.data.fetcher import DataFetcher
from src.data.fx_loader import load_fx_for_fms
from src.data.storage import StorageManager
from src.logic.analysis import FMSCalculator
from src.logic.fms_features import PRODUCTION_FORMULA_ID
from src.logic.universe import UniverseSimulator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_END_DATE = "2026-12-07"
DEFAULT_REPORT_PATH = Path("logs/fms_lab/stage3_prefilter/repair_report.json")
SEAM_DATES: Tuple[str, ...] = (
    "2025-12-15",
    "2025-12-16",
    "2026-03-30",
    "2026-03-31",
)
SEAM_CHECK_EXACT: Tuple[str, ...] = ("2025-12-15", "2026-03-30")
LIVE_VERIFY_DATES: Tuple[str, ...] = ("2026-05-15", "2026-06-15")


def _scan_batch(args: Tuple[List[str], str, Set[str]]) -> List[Dict[str, Any]]:
    paths, data_dir, master_set = args
    seam_ts = [pd.Timestamp(d) for d in SEAM_DATES]
    exact_ts = [pd.Timestamp(d) for d in SEAM_CHECK_EXACT]
    recent_start = pd.Timestamp("2025-11-01")
    hist_start = pd.Timestamp("2017-01-01")
    stale_lo = pd.Timestamp("2025-11-01")
    stale_hi = pd.Timestamp("2026-04-30")

    results: List[Dict[str, Any]] = []
    for p_str in paths:
        p = Path(p_str)
        ticker = p.stem
        try:
            df = pd.read_parquet(p)
        except Exception as exc:
            results.append(
                {"ticker": ticker, "error": str(exc), "reasons": ["read_error"]}
            )
            continue
        if df is None or df.empty or "Close" not in df.columns:
            continue
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        if df.index.has_duplicates:
            df = df[~df.index.duplicated(keep="last")]

        close = pd.to_numeric(df["Close"], errors="coerce")
        ret = close.pct_change(fill_method=None)
        min_dt = pd.Timestamp(df.index.min()).normalize()
        max_dt = pd.Timestamp(df.index.max()).normalize()

        reasons: List[str] = []
        exact_hits: Dict[str, float] = {}
        for d_ts in exact_ts:
            if d_ts in ret.index and pd.notna(ret.loc[d_ts]) and abs(float(ret.loc[d_ts])) > 0.50:
                exact_hits[str(d_ts.date())] = float(ret.loc[d_ts])

        # 1) Known seam dates |ret| > 50%
        for d_ts in seam_ts:
            if d_ts in ret.index and pd.notna(ret.loc[d_ts]) and abs(float(ret.loc[d_ts])) > 0.50:
                reasons.append(f"seam_{d_ts.strftime('%Y%m%d')}")
                break

        # 2) Recent era (2025-11+) extreme jump (>+100% or <-55%)
        ret_rec = ret.loc[ret.index >= recent_start].dropna()
        if not ret_rec.empty and ((ret_rec > 1.00).any() or (ret_rec < -0.55).any()):
            reasons.append("recent_extreme_jump")

        # 3) Full history (2017+) extreme jump (>+300% or <-75%) or Adj/Close ratio jump >10%
        ret_hist = ret.loc[ret.index >= hist_start].dropna()
        if not ret_hist.empty and ((ret_hist > 3.00).any() or (ret_hist < -0.75).any()):
            reasons.append("hist_extreme_jump")

        if "Adj Close" in df.columns:
            adj = pd.to_numeric(df["Adj Close"], errors="coerce")
            valid = (close.abs() > 1e-12) & close.notna() & adj.notna()
            if valid.sum() >= 2:
                ratio = (adj[valid] / close[valid]).loc[lambda s: s.index >= hist_start]
                r_chg = ratio.pct_change(fill_method=None).abs().dropna()
                if not r_chg.empty and (r_chg > 0.10).any():
                    reasons.append("adj_ratio_jump")

        # 4) Stale master-list US/KR ticker stuck in 2025-11..2026-04
        in_master = ticker in master_set
        is_us_or_kr = not ticker.endswith((".HK", ".T"))
        if in_master and is_us_or_kr and stale_lo <= max_dt <= stale_hi:
            reasons.append("stale_master_202511_202604")

        if reasons or exact_hits:
            results.append(
                {
                    "ticker": ticker,
                    "in_master": in_master,
                    "min_date": str(min_dt.date()),
                    "max_date": str(max_dt.date()),
                    "n_rows": int(len(df)),
                    "reasons": reasons,
                    "exact_seam_hits": exact_hits,
                }
            )
    return results


def scan_data_dir(
    data_dir: Path,
    master_set: Set[str],
    *,
    workers: int = 4,
) -> Dict[str, Any]:
    files = sorted(str(p) for p in data_dir.glob("*.parquet"))
    n_files = len(files)
    batch_size = max(1, (n_files + workers * 4 - 1) // (workers * 4))
    batches = [
        (files[i : i + batch_size], str(data_dir), master_set)
        for i in range(0, n_files, batch_size)
    ]

    findings: List[Dict[str, Any]] = []
    if workers <= 1:
        for b in batches:
            findings.extend(_scan_batch(b))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for chunk_res in ex.map(_scan_batch, batches):
                findings.extend(chunk_res)

    exact_counts = {d: 0 for d in SEAM_CHECK_EXACT}
    reason_counts: Dict[str, int] = {}
    for row in findings:
        for d in row.get("exact_seam_hits", {}):
            exact_counts[d] = exact_counts.get(d, 0) + 1
        for r in row.get("reasons", []):
            reason_counts[r] = reason_counts.get(r, 0) + 1

    return {
        "n_scanned": n_files,
        "n_flagged": len(findings),
        "exact_seam_gt50_counts": exact_counts,
        "reason_counts": reason_counts,
        "findings": sorted(findings, key=lambda x: x["ticker"]),
    }


def _repair_worker(
    args: Tuple[List[Dict[str, Any]], str, str, float]
) -> List[Dict[str, Any]]:
    items, data_dir_str, end_date_str, jitter_sec = args
    data_dir = Path(data_dir_str)
    fetcher = DataFetcher(max_retries=5, initial_delay=1.5)
    end_excl = (pd.Timestamp(end_date_str) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    floor_start = pd.Timestamp("2015-12-14")
    pid = os.getpid()

    outcomes: List[Dict[str, Any]] = []
    for item in items:
        ticker = item["ticker"]
        p = data_dir / f"{ticker}.parquet"
        old_min = pd.Timestamp(item.get("min_date", "2015-12-14"))
        old_max = pd.Timestamp(item.get("max_date", "2015-12-14"))
        fetch_start = min(old_min, floor_start).strftime("%Y-%m-%d")
        reasons = item.get("reasons", [])

        if jitter_sec > 0:
            time.sleep(random.uniform(jitter_sec * 0.5, jitter_sec * 1.5))

        try:
            new_df = fetcher.fetch_history(ticker, start=fetch_start, end=end_excl)
        except Exception as exc:
            outcomes.append(
                {
                    "ticker": ticker,
                    "status": "error",
                    "error": str(exc),
                    "reasons": reasons,
                }
            )
            continue

        if (
            new_df is None
            or new_df.empty
            or isinstance(new_df.columns, pd.MultiIndex)
            or not all(c in new_df.columns for c in ("Open", "High", "Low", "Close", "Volume"))
        ):
            outcomes.append(
                {
                    "ticker": ticker,
                    "status": "kept_local_empty",
                    "old_max": str(old_max.date()),
                    "reasons": reasons,
                }
            )
            continue

        if not isinstance(new_df.index, pd.DatetimeIndex):
            new_df.index = pd.to_datetime(new_df.index)
        new_df = new_df.sort_index()
        if new_df.index.has_duplicates:
            new_df = new_df[~new_df.index.duplicated(keep="last")]

        new_max = pd.Timestamp(new_df.index.max()).normalize()
        # Defensive guard: never overwrite with an older tail unless seam was severely corrupted
        is_seam_corrupt = any(r != "stale_master_202511_202604" for r in reasons)
        if new_max < old_max - pd.Timedelta(days=5) and not is_seam_corrupt:
            outcomes.append(
                {
                    "ticker": ticker,
                    "status": "kept_local_shorter",
                    "old_max": str(old_max.date()),
                    "new_max": str(new_max.date()),
                    "reasons": reasons,
                }
            )
            continue

        if not is_seam_corrupt and new_max <= old_max:
            outcomes.append(
                {
                    "ticker": ticker,
                    "status": "delisted_or_unchanged",
                    "old_max": str(old_max.date()),
                    "new_max": str(new_max.date()),
                    "reasons": reasons,
                }
            )
            continue

        tmp_path = data_dir / f"{ticker}.parquet.tmp.{pid}"
        try:
            new_df.to_parquet(tmp_path)
            os.replace(tmp_path, p)
        except Exception as exc:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            outcomes.append(
                {
                    "ticker": ticker,
                    "status": "write_error",
                    "error": str(exc),
                    "reasons": reasons,
                }
            )
            continue

        status = "repaired_seam" if is_seam_corrupt else "refreshed_stale"
        outcomes.append(
            {
                "ticker": ticker,
                "status": status,
                "old_max": str(old_max.date()),
                "new_max": str(new_max.date()),
                "n_rows": int(len(new_df)),
                "reasons": reasons,
            }
        )
    return outcomes


class _RamCachedStorage(StorageManager):
    def __init__(self, data_dir: str = "data") -> None:
        super().__init__(data_dir=data_dir)
        self._ram: Dict[str, Optional[pd.DataFrame]] = {}

    def load_data(self, ticker: str) -> Optional[pd.DataFrame]:
        if ticker not in self._ram:
            self._ram[ticker] = super().load_data(ticker)
        return self._ram[ticker]


def verify_live_top20(
    data_dir: Path,
    dates: Sequence[str] = LIVE_VERIFY_DATES,
) -> Dict[str, Any]:
    storage = _RamCachedStorage(data_dir=str(data_dir))
    master_list = load_master_list(storage)
    fx_usd, fx_jpy, fx_hkd = load_fx_for_fms()
    uni_sim = UniverseSimulator(storage)

    out: Dict[str, Any] = {}
    for d_str in dates:
        dt = pd.Timestamp(d_str)
        uni = uni_sim.get_valid_universe(dt, list(master_list))
        data_map: Dict[str, pd.DataFrame] = {}
        for t in uni:
            df = storage.load_data(t)
            if df is not None:
                sl = df[df.index <= dt]
                if not sl.empty:
                    data_map[t] = sl
        frames = FMSCalculator.calculate_fms_multi(
            data_map,
            fx_usdkrw=fx_usd,
            fx_jpykrw=fx_jpy,
            fx_hkdkrw=fx_hkd,
            formula_ids=[PRODUCTION_FORMULA_ID],
        )
        fdf = frames[PRODUCTION_FORMULA_ID].sort_values("FMS", ascending=False)
        top20 = fdf.head(20)
        top20_list = [
            {
                "ticker": str(t),
                "fms": round(float(row["FMS"]), 2),
                "tradeable": bool(row["Tradeable"]),
            }
            for t, row in top20.iterrows()
        ]
        n_hk_top20 = sum(1 for x in top20_list if x["ticker"].endswith(".HK"))
        n_tr_top20 = sum(1 for x in top20_list if x["tradeable"])
        out[d_str] = {
            "universe_size": len(uni),
            "n_us": sum(1 for t in uni if not t.endswith((".KS", ".KQ", ".HK", ".T"))),
            "n_kr": sum(1 for t in uni if t.endswith((".KS", ".KQ"))),
            "n_hk": sum(1 for t in uni if t.endswith(".HK")),
            "top20_tradeable_count": n_tr_top20,
            "top20_hk_count": n_hk_top20,
            "max_fms": round(float(top20["FMS"].iloc[0]), 2) if len(top20) else None,
            "top20": top20_list,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan and repair split-seam & stale Parquet corruption in data/."
    )
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--end-date", type=str, default=DEFAULT_END_DATE)
    parser.add_argument("--jitter-sec", type=float, default=0.15)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--skip-live-verify", action="store_true")
    parser.add_argument(
        "--report-path", type=str, default=str(DEFAULT_REPORT_PATH)
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    storage = StorageManager(data_dir=str(data_dir))
    master_list = load_master_list(storage)
    master_set = set(master_list)

    logger.info("Scanning %s (master=%d, workers=%d)...", data_dir, len(master_set), args.workers)
    before_scan = scan_data_dir(data_dir, master_set, workers=args.workers)
    logger.info(
        "BEFORE scan: scanned=%d flagged=%d exact_seam_gt50=%s reasons=%s",
        before_scan["n_scanned"],
        before_scan["n_flagged"],
        before_scan["exact_seam_gt50_counts"],
        before_scan["reason_counts"],
    )

    report: Dict[str, Any] = {
        "end_date": args.end_date,
        "workers": args.workers,
        "before_scan": {
            "n_scanned": before_scan["n_scanned"],
            "n_flagged": before_scan["n_flagged"],
            "exact_seam_gt50_counts": before_scan["exact_seam_gt50_counts"],
            "reason_counts": before_scan["reason_counts"],
        },
    }

    if args.dry_run:
        logger.info("Dry-run complete in %.1fs; no files modified.", time.perf_counter() - t0)
        return

    if not args.verify_only:
        # Prioritize seam-corrupted tickers first, then stale master tickers
        targets = [f for f in before_scan["findings"] if f.get("reasons")]
        targets.sort(
            key=lambda x: (
                0 if any(r != "stale_master_202511_202604" for r in x["reasons"]) else 1,
                x["ticker"],
            )
        )
        logger.info("Repairing %d flagged tickers with workers=%d...", len(targets), args.workers)

        chunk_sz = 25
        work_chunks = [
            (targets[i : i + chunk_sz], str(data_dir), args.end_date, args.jitter_sec)
            for i in range(0, len(targets), chunk_sz)
        ]

        outcomes: List[Dict[str, Any]] = []
        done_chunks = 0
        if args.workers <= 1:
            for wc in work_chunks:
                outcomes.extend(_repair_worker(wc))
                done_chunks += 1
                logger.info("Repair progress: %d/%d batches (%d tickers)", done_chunks, len(work_chunks), len(outcomes))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(_repair_worker, wc): idx for idx, wc in enumerate(work_chunks)}
                for fut in as_completed(futs):
                    res = fut.result()
                    outcomes.extend(res)
                    done_chunks += 1
                    if done_chunks % 5 == 0 or done_chunks == len(work_chunks):
                        status_tally: Dict[str, int] = {}
                        for o in outcomes:
                            st = o["status"]
                            status_tally[st] = status_tally.get(st, 0) + 1
                        logger.info(
                            "Repair progress: %d/%d batches (%d/%d tickers) %s",
                            done_chunks,
                            len(work_chunks),
                            len(outcomes),
                            len(targets),
                            status_tally,
                        )

        status_counts: Dict[str, int] = {}
        for o in outcomes:
            st = o["status"]
            status_counts[st] = status_counts.get(st, 0) + 1
        logger.info("Repair phase done: %s", status_counts)

        after_scan = scan_data_dir(data_dir, master_set, workers=args.workers)
        logger.info(
            "AFTER scan: scanned=%d flagged=%d exact_seam_gt50=%s reasons=%s",
            after_scan["n_scanned"],
            after_scan["n_flagged"],
            after_scan["exact_seam_gt50_counts"],
            after_scan["reason_counts"],
        )
        report["repair_status_counts"] = status_counts
        report["after_scan"] = {
            "n_scanned": after_scan["n_scanned"],
            "n_flagged": after_scan["n_flagged"],
            "exact_seam_gt50_counts": after_scan["exact_seam_gt50_counts"],
            "reason_counts": after_scan["reason_counts"],
            "remaining_exact_seam_tickers": [
                {
                    "ticker": f["ticker"],
                    "exact_seam_hits": f["exact_seam_hits"],
                }
                for f in after_scan["findings"]
                if f.get("exact_seam_hits")
            ],
        }
        report["outcomes"] = outcomes

    if not args.skip_live_verify:
        logger.info("Running Live Top-20 verification on %s...", LIVE_VERIFY_DATES)
        live_ver = verify_live_top20(data_dir, LIVE_VERIFY_DATES)
        report["live_top20_after"] = live_ver
        for d_str, info in live_ver.items():
            logger.info(
                "LIVE %s: uni=%d (US=%d, KR=%d, HK=%d) | Top20 Tradeable=%d/20, HK=%d, maxFMS=%s",
                d_str,
                info["universe_size"],
                info["n_us"],
                info["n_kr"],
                info["n_hk"],
                info["top20_tradeable_count"],
                info["top20_hk_count"],
                info["max_fms"],
            )
            logger.info(
                "  Top20 tickers: %s",
                [(x["ticker"], x["fms"], x["tradeable"]) for x in info["top20"]],
            )

    report["wall_sec"] = round(time.perf_counter() - t0, 2)
    rpath = Path(args.report_path)
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved repair report to %s (wall %.1fs)", rpath, report["wall_sec"])


if __name__ == "__main__":
    main()
