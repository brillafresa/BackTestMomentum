
import argparse
import logging
import os
import sys
from typing import Any, Dict, List, Optional

import pandas as pd

from src.data.loader import SymbolLoader
from src.data.storage import StorageManager
from src.data.ensure_history import (
    ensure_universe,
    market_last_from_storage,
    needed_end_ts,
)
from src.engine.monte_carlo import MonteCarloRunner
from src.engine.run_process import PID_FILE, clear_pid, write_pid
from src.logic.run_period import (
    DEFAULT_FIXED_DAYS,
    REFERENCE_TICKERS,
    RunPeriodError,
    get_data_bounds,
    resolve_fixed_period,
)
from src.logic.champion_rules import DEFAULT_STRATEGY_PRESET, STRATEGY_PRESETS
from src.logic.fms_features import PRODUCTION_FORMULA_ID
from src.logic.fms_lab.formulas_step25 import STEP25_FORMULA_IDS
from src.logic.initial_snapshot import (
    load_snapshot_file,
    report_missing_tickers,
    resolve_snapshot_path,
    snapshot_kwargs_from_env_or_default,
)
from src.metadata import APP_VERSION

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SEED_SYMBOLS = ["VOO", "QQQ", "IAU", "102110.KS"]


def prepare_data(
    master_list,
    storage,
    sample_size=None,
    fetch: bool = True,
    needed_end: Optional[pd.Timestamp] = None,
    fetcher=None,
    extra_tickers: Optional[List[str]] = None,
    *,
    cap_with_market_last: bool = True,
):
    """
    Ensure OHLCV parquet for the master list (incremental when ``fetch``).

    sample_size: If set, slice the master list (dry-run mix).
    fetch: False = local cache only (missing symbols are skipped and counted).
    needed_end: target coverage end (default: today). Case A/B/C via ensure_history.
    extra_tickers: optional holdings (e.g. initial snapshot) unioned into the subset.
    cap_with_market_last: If True, skip incremental past REFERENCE calendar last
        (delisted / no session). Must be False when ensuring the REFERENCE
        tickers themselves — otherwise a stale VOO/KS last date caps the target
        and never extends ``get_data_bounds``.
    """
    seed_symbols = SEED_SYMBOLS
    extras = [t for t in (extra_tickers or []) if t]
    
    if sample_size:
        # Mix 30 US, 15 Korean, 10 Hong Kong symbols for cross-market testing
        us_subset = [
            s
            for s in master_list
            if not (s.endswith(".KS") or s.endswith(".KQ") or s.endswith(".HK") or s.endswith(".T"))
        ][:30]
        kr_subset = [s for s in master_list if s.endswith(".KS") or s.endswith(".KQ")][:15]
        hk_subset = [s for s in master_list if s.endswith(".HK")][:10]
        subset = us_subset + kr_subset + hk_subset
        if not subset:
            subset = master_list[:sample_size]
        subset = list(set(subset + seed_symbols + extras))
        logger.info(f"Preparing data for {len(subset)} symbols (DRY RUN SUBSET + SEED)...")
    else:
        subset = list(set(list(master_list) + seed_symbols + extras))
        logger.info(f"Preparing data for {len(subset)} symbols (FULL LIST + SEED)...")

    if not fetch:
        cached = [t for t in subset if storage.exists(t)]
        missing_extra = [t for t in extras if not storage.exists(t)]
        if missing_extra:
            logger.warning(
                "Snapshot tickers missing from local cache (--no-fetch): %s",
                ", ".join(missing_extra),
            )
        logger.info(
            "--no-fetch: using local cache only (%s cached, %s missing skipped)",
            len(cached),
            len(subset) - len(cached),
        )
        return cached

    from src.data.fetcher import DataFetcher

    fetcher = fetcher if fetcher is not None else DataFetcher()
    target = needed_end_ts(needed_end)
    market_last = (
        market_last_from_storage(storage, REFERENCE_TICKERS)
        if cap_with_market_last
        else None
    )
    ensure_universe(
        storage,
        fetcher,
        subset,
        target,
        market_last=market_last,
    )
    if extras:
        still = report_missing_tickers(extras, storage=storage)
        if still:
            logger.warning(
                "Snapshot tickers still missing after ensure: %s",
                ", ".join(still),
            )
    return [t for t in subset if storage.exists(t)]

def _valid_date(value: str) -> str:
    import datetime

    try:
        datetime.datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        raise argparse.ArgumentTypeError(f"날짜 형식은 YYYY-MM-DD 입니다: {value!r}")
    return value


def parse_run_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Momentum Backtest Simulation')
    parser.add_argument('--full', action='store_true', help='Run full scale simulation (All symbols, 1000 runs)')
    parser.add_argument('--start-date', type=_valid_date, default=None,
                        help='Fixed-date run start (YYYY-MM-DD; weekend snaps to next Monday)')
    parser.add_argument('--end-date', type=_valid_date, default=None,
                        help='Fixed-date run end (YYYY-MM-DD; weekend snaps to previous Friday)')
    parser.add_argument('--days', type=int, default=None,
                        help=f'Fixed-date run length in business days after start (default {DEFAULT_FIXED_DAYS})')
    parser.add_argument('--no-fetch', action='store_true',
                        help='Local parquet cache only (no data / benchmark download)')
    parser.add_argument('--fms-formula', default=PRODUCTION_FORMULA_ID,
                        choices=[PRODUCTION_FORMULA_ID, *STEP25_FORMULA_IDS],
                        help='FMS scorer (default: production alive_pullback_v5; '
                             'step25_* = Step 3B opt-in candidates, FMS = k * raw)')
    parser.add_argument('--strategy-preset', default=DEFAULT_STRATEGY_PRESET,
                        choices=list(STRATEGY_PRESETS),
                        help='Portfolio rule set (default: v2.1.0 T2 rearm; '
                             'v2.0.0 = frozen B0 champion; '
                             'legacy_v125 = plain v1.25.0 StrategyEngine)')
    args = parser.parse_args(argv)

    if args.start_date is None:
        if args.end_date is not None or args.days is not None:
            parser.error("--end-date / --days 는 --start-date 와 함께 사용해야 합니다.")
    else:
        if args.full:
            parser.error("--full 과 --start-date 는 함께 사용할 수 없습니다.")
        if args.end_date is not None and args.days is not None:
            parser.error("--end-date 와 --days 는 함께 사용할 수 없습니다.")

    if args.start_date is not None:
        args.mode = "fixed"
        args.n_sim = 1
        if args.end_date is not None:
            args.fixed_days = None
        else:
            args.fixed_days = args.days if args.days is not None else DEFAULT_FIXED_DAYS
        args.days = args.fixed_days
        args.sample = None
        args.out_file = "logs/simulation_report_fixed.csv"
    elif args.full:
        args.mode = "full"
        args.n_sim, args.days, args.sample = 1000, 252, None
        args.out_file = "logs/simulation_report_full.csv"
    else:
        args.mode = "dry"
        args.n_sim, args.days, args.sample = 1, 60, 50
        args.out_file = "logs/simulation_report_dry.csv"
    return args


def backtester_kwargs_for(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    """CLI + optional initial-snapshot overrides (``None`` = pure production defaults)."""
    kwargs: Dict[str, Any] = {}
    if getattr(args, "fms_formula", PRODUCTION_FORMULA_ID) != PRODUCTION_FORMULA_ID:
        kwargs["fms_formula_id"] = args.fms_formula
    preset = getattr(args, "strategy_preset", DEFAULT_STRATEGY_PRESET)
    if preset != DEFAULT_STRATEGY_PRESET:
        kwargs["strategy_preset"] = preset
    snap_kwargs = snapshot_kwargs_from_env_or_default()
    if snap_kwargs:
        kwargs.update(snap_kwargs)
        logger.info(
            "Initial snapshot active: %s (seed skipped; capital from JSON)",
            snap_kwargs.get("initial_snapshot_path"),
        )
    return kwargs or None


def main(argv: Optional[List[str]] = None, *, storage: Optional[StorageManager] = None) -> int:
    args = parse_run_args(argv)
    logger.info("BackTestMomentum %s", APP_VERSION)
    os.makedirs("logs", exist_ok=True)
    storage = storage if storage is not None else StorageManager("data")
    today = needed_end_ts(None)

    snapshot_tickers: List[str] = []
    snap_path = resolve_snapshot_path()
    if snap_path:
        try:
            snap = load_snapshot_file(snap_path)
            snapshot_tickers = snap.resolved_tickers()
            missing = report_missing_tickers(snapshot_tickers, storage=storage)
            if missing:
                logger.warning(
                    "Snapshot tickers not in local cache before prepare_data: %s",
                    ", ".join(missing),
                )
        except ValueError as e:
            print(f"[스냅샷 오류] {e}")
            logger.error("Initial snapshot rejected: %s", e)
            return 2

    period = None
    if args.mode == "fixed":
        logger.info("Starting Event-Driven Backtesting System (FIXED DATE)...")
        # Ensure REFERENCE first so get_data_bounds reflects extended history.
        if not args.no_fetch:
            # Do not cap to market_last here — refs define bounds; stale cache
            # must be allowed to extend through today before resolve_fixed_period.
            prepare_data(
                list(REFERENCE_TICKERS),
                storage,
                fetch=True,
                needed_end=today,
                extra_tickers=snapshot_tickers,
                cap_with_market_last=False,
            )
        try:
            period = resolve_fixed_period(
                args.start_date,
                end=args.end_date,
                n_days=args.fixed_days,
                bounds=get_data_bounds(storage),
            )
        except RunPeriodError as e:
            print(f"[기간 오류] {e.message}")
            logger.error("Run period rejected (%s): %s", e.code, e.message)
            return 2
        print(period.summary_ko())
    elif args.mode == "full":
        logger.info("Starting Event-Driven Backtesting System (FULL SCALE)...")
    else:
        logger.info("Starting Event-Driven Backtesting System (DRY RUN)...")

    write_pid(PID_FILE)
    try:
        loader = SymbolLoader(".")
        master_list = loader.get_master_list()
        logger.info(f"Loaded {len(master_list)} symbols in Master List.")

        master_needed_end = period.end if period is not None else today
        valid_subset = prepare_data(
            master_list,
            storage,
            sample_size=args.sample,
            fetch=not args.no_fetch,
            needed_end=master_needed_end,
            extra_tickers=snapshot_tickers,
        )
        if snapshot_tickers:
            valid_subset = sorted(set(valid_subset) | set(snapshot_tickers))

        bt_kwargs = backtester_kwargs_for(args)
        runner = MonteCarloRunner(storage, valid_subset, fetch_benchmark=not args.no_fetch)
        if period is not None:
            logger.info("Running fixed-date simulation (%s decision days)...", period.decision_days)
            runner.run_fixed(
                period, output_file=args.out_file, backtester_kwargs=bt_kwargs
            )
        else:
            logger.info(f"Running Monte Carlo Simulation ({args.n_sim} runs, {args.days} days)...")
            runner.run(
                n_simulations=args.n_sim,
                days_per_sim=args.days,
                output_file=args.out_file,
                backtester_kwargs=bt_kwargs,
            )

        report = runner.get_report()
        print("\n--- Final Simulation Report ---")
        print(report)
    finally:
        clear_pid(PID_FILE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
