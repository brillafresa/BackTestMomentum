
import pandas as pd
import numpy as np
import random
import logging
from typing import List, Dict
from src.engine.backtester import Backtester
from src.data.storage import StorageManager
from src.data.loader import SymbolLoader

logger = logging.getLogger(__name__)

class MonteCarloRunner:
    def __init__(self, storage: StorageManager, master_list: List[str]):
        self.storage = storage
        self.master_list = master_list
        self.results = []

    def run(self, n_simulations: int = 10, days_per_sim: int = 252):
        # Determine valid date range
        # We need a start date such that update can run for 'days_per_sim'
        # Check coverage of master list? Or just assume 2010-2024
        # Let's check a few major tickers to find common range?
        # Or just pick random dates and if data is missing, the backtester handles it (gracefully empty).
        
        start_year = 2015
        end_year = 2024
        
        # Possible start dates
        date_range = pd.date_range(start=f"{start_year}-01-01", end=f"{end_year}-01-01", freq='B')
        
        # We need (end_date - start_date) >= days_per_sim
        valid_starts = date_range[:-days_per_sim]
        
        if len(valid_starts) == 0:
            logger.error("No valid start dates for simulation duration")
            return

        for i in range(n_simulations):
            start_date = random.choice(valid_starts)
            # Find index
            idx = date_range.get_loc(start_date)
            end_date = date_range[idx + days_per_sim]
            
            logger.info(f"--- Simulation {i+1}/{n_simulations} : {start_date.date()} to {end_date.date()} ---")
            
            bt = Backtester(start_date, end_date, initial_capital=100_000_000, storage=self.storage)
            bt.set_master_list(self.master_list)
            bt.run()
            
            self.collect_metrics(bt.history)
            
    def collect_metrics(self, history: List[Dict]):
        if not history:
            return

        df = pd.DataFrame(history).set_index('date')
        initial_equity = df['equity'].iloc[0]
        final_equity = df['equity'].iloc[-1]
        
        # Returns
        total_return = (final_equity / initial_equity) - 1.0
        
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
            'cagr': cagr,
            'mdd': max_dd
        })

    def get_report(self) -> pd.DataFrame:
        return pd.DataFrame(self.results)
