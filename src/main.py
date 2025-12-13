
import logging
import os
import pandas as pd
from src.data.loader import SymbolLoader
from src.data.storage import StorageManager
from src.data.fetcher import DataFetcher
from src.engine.monte_carlo import MonteCarloRunner

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def prepare_data(master_list, storage):
    """
    Pre-fetch data for the master list into storage if not exists.
    For dry-run, we might want to just fetch a few.
    """
    fetcher = DataFetcher()
    
    # For testing, let's just pick top 50 symbols to avoid massive download
    # In real usage, we'd fetch all (8000+).
    subset = master_list[:50]
    logger.info(f"Preparing data for {len(subset)} symbols (subset for dry-run)...")
    
    for ticker in subset:
        if not storage.exists(ticker):
            logger.info(f"Fetching {ticker}...")
            df = fetcher.fetch_history(ticker, period="10y") # Ensure we have enough history
            if not df.empty:
                storage.save_data(ticker, df)
            else:
                logger.warning(f"Failed to fetch {ticker}")

    return subset

def main():
    logger.info("Starting Event-Driven Backtesting System (Dry Run)...")
    
    # Setup components
    loader = SymbolLoader(".")
    storage = StorageManager("data")
    
    # Load Master List
    master_list = loader.get_master_list()
    logger.info(f"Loaded {len(master_list)} symbols in Master List.")
    
    # Prepare Data (subset for quick verification)
    valid_subset = prepare_data(master_list, storage)
    
    # Run Monte Carlo
    # Short duration for test
    runner = MonteCarloRunner(storage, valid_subset)
    
    logger.info("Running Monte Carlo Simulation (1 run, 60 days)...")
    runner.run(n_simulations=1, days_per_sim=60)
    
    # Report
    report = runner.get_report()
    print("\n--- Simulation Report ---")
    print(report)
    
    if not report.empty:
        report.to_csv("logs/simulation_report.csv")
        logger.info("Report saved to logs/simulation_report.csv")

if __name__ == "__main__":
    main()
