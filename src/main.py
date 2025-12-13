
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
    """
    fetcher = DataFetcher()
    
    # Use FULL master list now
    subset = master_list
    logger.info(f"Preparing data for {len(subset)} symbols (FULL LIST)...")
    
    # In a full run, we might want to paralellize or just let it run.
    # Since DataFetcher has backoff, it might take long serially.
    # But for now, we stick to serial to be safe and robust as requested.
    
    count = 0
    for ticker in subset:
        if not storage.exists(ticker):
            count += 1
            if count % 10 == 0:
                logger.info(f"Fetching progress: {count}/{len(subset)}")
            
            logger.info(f"Fetching {ticker}...")
            df = fetcher.fetch_history(ticker, period="10y") # Ensure we have enough history
            if not df.empty:
                storage.save_data(ticker, df)
            else:
                logger.warning(f"Failed to fetch {ticker}")

    return subset

def main():
    logger.info("Starting Event-Driven Backtesting System (Full Scale)...")
    
    # Ensure logs dir exists
    if not os.path.exists("logs"):
        os.makedirs("logs")

    # Setup components
    loader = SymbolLoader(".")
    storage = StorageManager("data")
    
    # Load Master List
    master_list = loader.get_master_list()
    logger.info(f"Loaded {len(master_list)} symbols in Master List.")
    
    # Prepare Data
    valid_subset = prepare_data(master_list, storage)
    
    # Run Monte Carlo
    # Full scale: 1000 iter
    runner = MonteCarloRunner(storage, valid_subset)
    
    logger.info("Running Monte Carlo Simulation (1000 runs, 252 days)...")
    runner.run(n_simulations=1000, days_per_sim=252, output_file="logs/simulation_report.csv")
    
    # Final Report (Redundant if incremental works, but safe)
    report = runner.get_report()
    print("\n--- Final Simulation Report ---")
    print(report)
    
    # Saved incrementally, but save again to verify
    if not report.empty:
        report.to_csv("logs/simulation_report_final.csv")
        logger.info("Final report saved to logs/simulation_report_final.csv")

if __name__ == "__main__":
    main()
