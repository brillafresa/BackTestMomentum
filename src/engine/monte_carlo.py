import os
import pandas as pd
import random
import logging
from datetime import datetime
from typing import Any, List, Dict, Optional

from src.engine.backtester import Backtester
from src.engine.chart_export import export_run_charts
from src.engine.run_registry import (
    MANIFEST_NAME,
    REGISTRY_NAME,
    append_registry,
    build_manifest,
    write_manifest,
)
from src.data.storage import StorageManager
from src.logic.run_period import (
    CALENDAR_WEEKDAY,
    RUN_MODE_FIXED,
    RUN_MODE_RANDOM,
    RUN_MODE_UNSPECIFIED,
    RunPeriod,
)
from src.logic.sim_bounds import MIN_BACKTEST_START
from src.metadata import APP_VERSION

logger = logging.getLogger(__name__)

RANDOM_CALENDAR_END = pd.Timestamp("2024-01-01")
INITIAL_CAPITAL = 300_000_000


class MonteCarloRunner:
    def __init__(
        self,
        storage: StorageManager,
        master_list: List[str],
        benchmark_data: Optional[pd.DataFrame] = None,
        fetch_benchmark: bool = True,
        export_charts: bool = True,
    ):
        self.storage = storage
        self.master_list = master_list
        self.results = []
        self.export_charts = export_charts

        # Benchmark (VOO): injected > ensure incremental (production) > local (--no-fetch)
        if benchmark_data is not None:
            self.voo_data = benchmark_data
        elif fetch_benchmark:
            from src.data.fetcher import DataFetcher
            from src.data.ensure_history import ensure_ticker_history, needed_end_ts

            logger.info("Ensuring Benchmark Data (VOO)...")
            ensure_ticker_history(
                storage,
                DataFetcher(),
                "VOO",
                needed_end_ts(None),
            )
            self.voo_data = storage.load_data("VOO")
        else:
            self.voo_data = storage.load_data("VOO")
        if self.voo_data is None:
            self.voo_data = pd.DataFrame()
        if self.voo_data.empty:
            logger.warning("No VOO data. Benchmark comparison will be disabled.")

    @staticmethod
    def valid_start_dates(
        days_per_sim: int = 252,
        end: Optional[pd.Timestamp] = None,
    ) -> pd.DatetimeIndex:
        """Business-day starts at/after ``MIN_BACKTEST_START`` with room for ``days_per_sim``."""
        end_ts = pd.Timestamp(end) if end is not None else RANDOM_CALENDAR_END
        date_range = pd.bdate_range(start=MIN_BACKTEST_START, end=end_ts)
        if len(date_range) <= days_per_sim:
            return pd.DatetimeIndex([])
        return date_range[:-days_per_sim]
    
    def run(
        self,
        n_simulations: int = 10,
        days_per_sim: int = 252,
        output_file: Optional[str] = None,
        calendar_end: Optional[pd.Timestamp] = None,
        backtester_kwargs: Optional[Dict[str, Any]] = None,
    ):
        calendar_end = pd.Timestamp(calendar_end) if calendar_end is not None else RANDOM_CALENDAR_END
        valid_starts = self.valid_start_dates(days_per_sim=days_per_sim, end=calendar_end)
        if len(valid_starts) == 0:
            logger.error(
                "No valid start dates for simulation duration "
                "(need MIN_BACKTEST_START=%s + %s days)",
                MIN_BACKTEST_START.date(),
                days_per_sim,
            )
            return

        # Full calendar used only to step end_date by business days
        date_range = pd.bdate_range(start=MIN_BACKTEST_START, end=calendar_end)
        
        simulation_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        for i in range(n_simulations):
            start_date = random.choice(list(valid_starts))
            idx = date_range.get_loc(start_date)
            if isinstance(idx, slice):
                idx = idx.start
            end_date = date_range[int(idx) + days_per_sim]

            logger.info(
                "--- Simulation %s/%s : %s to %s ---",
                i + 1,
                n_simulations,
                start_date.date(),
                end_date.date(),
            )
            run_period = {
                "run_mode": RUN_MODE_RANDOM,
                "requested_start": None,
                "requested_end": None,
                "requested_days": days_per_sim,
                "end_basis": "days",
                "applied_start": start_date.strftime("%Y-%m-%d"),
                "applied_end": end_date.strftime("%Y-%m-%d"),
                "elapsed_days": days_per_sim,
                "decision_days": days_per_sim + 1,
                "calendar": CALENDAR_WEEKDAY,
            }
            self._run_one(
                start_date,
                end_date,
                simulation_id=simulation_id,
                run_id=i + 1,
                run_meta={"run_mode": RUN_MODE_RANDOM, "run_period": run_period},
                output_file=output_file,
                backtester_kwargs=backtester_kwargs,
            )

    def run_fixed(
        self,
        period: RunPeriod,
        output_file: Optional[str] = None,
        backtester_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Backtester:
        """Single run over an already validated ``RunPeriod`` (see ``resolve_fixed_period``)."""
        simulation_id = "fixed_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        logger.info("--- Fixed-date simulation : %s ---", period.summary_ko())
        return self._run_one(
            period.start,
            period.end,
            simulation_id=simulation_id,
            run_id=1,
            run_meta={"run_mode": RUN_MODE_FIXED, "run_period": period.to_meta()},
            output_file=output_file,
            backtester_kwargs=backtester_kwargs,
        )

    def _run_one(
        self,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        *,
        simulation_id: str,
        run_id: int,
        run_meta: Dict[str, Any],
        output_file: Optional[str],
        backtester_kwargs: Optional[Dict[str, Any]],
    ) -> Backtester:
        bt = Backtester(
            start_date,
            end_date,
            initial_capital=INITIAL_CAPITAL,
            storage=self.storage,
            benchmark_data=self.voo_data,
            simulation_id=simulation_id,
            run_id=run_id,
            run_meta=run_meta,
            **(backtester_kwargs or {}),
        )
        bt.set_master_list(self.master_list)

        manifest_path = os.path.join(bt.snapshot_dir, simulation_id, f"run_{run_id}", MANIFEST_NAME)
        write_manifest(
            manifest_path,
            build_manifest(
                simulation_id,
                run_id,
                run_meta,
                fms_meta=bt._fms_meta,
                master_list_size=len(self.master_list),
            ),
        )

        bt.run()

        # End-of-turn chart PNGs/HTML for overnight dashboard review
        if self.export_charts:
            try:
                export_run_charts(
                    bt.history,
                    {
                        "initial_capital": bt.initial_capital,
                        "start_date": bt.start_date.strftime("%Y-%m-%d"),
                        "end_date": bt.end_date.strftime("%Y-%m-%d"),
                        "simulation_id": simulation_id,
                        "run_id": run_id,
                    },
                    log_dir=bt.log_dir,
                )
            except Exception as e:
                logger.error("Chart snapshot export failed for run %s: %s", run_id, e)

        metrics = self.collect_metrics(
            bt.history, simulation_id, run_id, run_mode=run_meta.get("run_mode", RUN_MODE_UNSPECIFIED)
        ) or {}

        period_meta = run_meta.get("run_period") or {}
        append_registry(
            os.path.join(bt.log_dir, REGISTRY_NAME),
            {
                **period_meta,
                **metrics,
                "simulation_id": simulation_id,
                "run_id": run_id,
                "run_mode": run_meta.get("run_mode", RUN_MODE_UNSPECIFIED),
                "app_version": APP_VERSION,
                "entry_gate_id": bt._fms_meta.get("entry_gate_id", ""),
                "finished_at": datetime.now().isoformat(timespec="seconds"),
            },
        )

        # Incremental Save
        if output_file:
            try:
                df_res = pd.DataFrame(self.results)
                df_res.to_csv(output_file, index=True)
                logger.info(f"Intermediate result saved to {output_file}")
            except Exception as e:
                logger.error(f"Failed to save intermediate result: {e}")
        return bt
            
    def collect_metrics(
        self,
        history: List[Dict],
        simulation_id: str,
        run_id: int,
        run_mode: str = RUN_MODE_UNSPECIFIED,
    ) -> Optional[Dict[str, Any]]:
        if not history:
            return None

        df = pd.DataFrame(history).set_index('date')
        initial_equity = df['equity'].iloc[0]
        final_equity = df['equity'].iloc[-1]
        
        # Returns
        total_return = (final_equity / initial_equity) - 1.0
        
        # Benchmark Return (VOO)
        voo_return = 0.0
        if not self.voo_data.empty:
            start_date = df.index[0]
            end_date = df.index[-1]
            try:
                # Find nearest available dates in VOO data if exact match fails
                # Using searchsorted or just truncate
                voo_slice = self.voo_data.loc[start_date:end_date]
                if not voo_slice.empty:
                    # Using Close or Adj Close
                    col = 'Adj Close' if 'Adj Close' in voo_slice.columns else 'Close'
                    v_start = voo_slice[col].iloc[0]
                    v_end = voo_slice[col].iloc[-1]
                    if v_start > 0:
                        voo_return = (v_end / v_start) - 1.0
            except Exception as e:
                logger.warning(f"Error calculating VOO return: {e}")
        
        # CAGR (simplified for fixed duration or calc actual days)
        days = (df.index[-1] - df.index[0]).days
        cagr = (final_equity / initial_equity) ** (365.0 / days) - 1.0 if days > 0 else 0.0
        
        # MDD
        roll_max = df['equity'].cummax()
        drawdown = (df['equity'] - roll_max) / roll_max
        max_dd = drawdown.min()
        
        row = {
            'start_date': df.index[0],
            'end_date': df.index[-1],
            'final_equity': final_equity,
            'total_return': total_return,
            'voo_return': voo_return,
            'cagr': cagr,
            'mdd': max_dd,
            'simulation_id': simulation_id,
            'run_id': run_id,
            'run_mode': run_mode,
        }
        self.results.append(row)
        return row

    def get_report(self) -> pd.DataFrame:
        return pd.DataFrame(self.results)
