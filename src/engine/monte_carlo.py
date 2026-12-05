
import pandas as pd
import random
import logging
from datetime import datetime
from typing import List, Dict, Optional

from src.engine.backtester import Backtester
from src.engine.chart_export import export_run_charts
from src.data.storage import StorageManager
from src.data.fetcher import DataFetcher
from src.logic.sim_bounds import MIN_BACKTEST_START

logger = logging.getLogger(__name__)


class MonteCarloRunner:
    def __init__(self, storage: StorageManager, master_list: List[str]):
        self.storage = storage
        self.master_list = master_list
        self.results = []
        
        # Prepare Benchmark Data (VOO)
        logger.info("Fetching Benchmark Data (VOO)...")
        fetcher = DataFetcher()
        self.voo_data = fetcher.fetch_history("VOO", period="10y") # Max history
        if self.voo_data.empty:
            logger.warning("Failed to fetch VOO data. Benchmark comparison will be disabled.")

    @staticmethod
    def valid_start_dates(
        days_per_sim: int = 252,
        end: Optional[pd.Timestamp] = None,
    ) -> pd.DatetimeIndex:
        """Business-day starts at/after ``MIN_BACKTEST_START`` with room for ``days_per_sim``."""
        end_ts = pd.Timestamp(end) if end is not None else pd.Timestamp("2024-01-01")
        date_range = pd.bdate_range(start=MIN_BACKTEST_START, end=end_ts)
        if len(date_range) <= days_per_sim:
            return pd.DatetimeIndex([])
        return date_range[:-days_per_sim]
    
    def run(self, n_simulations: int = 10, days_per_sim: int = 252, output_file: Optional[str] = None):
        valid_starts = self.valid_start_dates(days_per_sim=days_per_sim)
        if len(valid_starts) == 0:
            logger.error(
                "No valid start dates for simulation duration "
                "(need MIN_BACKTEST_START=%s + %s days)",
                MIN_BACKTEST_START.date(),
                days_per_sim,
            )
            return

        # Full calendar used only to step end_date by business days
        date_range = pd.bdate_range(
            start=MIN_BACKTEST_START, end=pd.Timestamp("2024-01-01")
        )
        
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
            
            bt = Backtester(start_date, end_date, initial_capital=300_000_000, 
                          storage=self.storage, 
                          benchmark_data=self.voo_data,
                          simulation_id=simulation_id,
                          run_id=i+1)
            bt.set_master_list(self.master_list)
            bt.run()

            # End-of-turn chart PNGs/HTML for overnight dashboard review
            try:
                export_run_charts(
                    bt.history,
                    {
                        "initial_capital": bt.initial_capital,
                        "start_date": bt.start_date.strftime("%Y-%m-%d"),
                        "end_date": bt.end_date.strftime("%Y-%m-%d"),
                        "simulation_id": simulation_id,
                        "run_id": i + 1,
                    },
                    log_dir=bt.log_dir,
                )
            except Exception as e:
                logger.error("Chart snapshot export failed for run %s: %s", i + 1, e)
            
            # Collect metrics with ID
            self.collect_metrics(bt.history, simulation_id, i+1)
            
            # Incremental Save
            if output_file:
                try:
                    df_res = pd.DataFrame(self.results)
                    df_res.to_csv(output_file, index=True)
                    logger.info(f"Intermediate result saved to {output_file}")
                except Exception as e:
                    logger.error(f"Failed to save intermediate result: {e}")
            
    def collect_metrics(self, history: List[Dict], simulation_id: str, run_id: int):
        if not history:
            return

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
        
        self.results.append({
            'start_date': df.index[0],
            'end_date': df.index[-1],
            'final_equity': final_equity,
            'total_return': total_return,
            'voo_return': voo_return,
            'cagr': cagr,
            'mdd': max_dd,
            'simulation_id': simulation_id,
            'run_id': run_id
        })

    def get_report(self) -> pd.DataFrame:
        return pd.DataFrame(self.results)
