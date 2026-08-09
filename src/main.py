
import logging
import os
from src.data.loader import SymbolLoader
from src.data.storage import StorageManager
from src.data.fetcher import DataFetcher
from src.engine.monte_carlo import MonteCarloRunner
from src.metadata import APP_VERSION

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

import argparse

def prepare_data(master_list, storage, sample_size=None):
    """
    Pre-fetch data for the master list into storage if not exists.
    sample_size: If set, slice the master list.
    """
    fetcher = DataFetcher()
    seed_symbols = ["VOO", "QQQ", "IAU", "102110.KS"]
    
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
        subset = list(set(subset + seed_symbols))
        logger.info(f"Preparing data for {len(subset)} symbols (DRY RUN SUBSET + SEED)...")
    else:
        subset = list(set(master_list + seed_symbols))
        logger.info(f"Preparing data for {len(subset)} symbols (FULL LIST + SEED)...")
    
    count = 0
    for ticker in subset:
        if not storage.exists(ticker):
            count += 1
            if count % 10 == 0:
                logger.info(f"Fetching progress: {count}/{len(subset)}")
            
            logger.info(f"Fetching {ticker}...")
            df = fetcher.fetch_history(ticker, period="10y") 
            if not df.empty:
                storage.save_data(ticker, df)
            else:
                logger.warning(f"Failed to fetch {ticker}")

    return subset

def main():
    parser = argparse.ArgumentParser(description='Momentum Backtest Simulation')
    parser.add_argument('--full', action='store_true', help='Run full scale simulation (All symbols, 1000 runs)')
    args = parser.parse_args()
    logger.info("BackTestMomentum %s", APP_VERSION)

    if args.full:
        logger.info("Starting Event-Driven Backtesting System (FULL SCALE)...")
        n_sim = 1000
        days = 252
        sample = None # All
        out_file = "logs/simulation_report_full.csv"
    else:
        logger.info("Starting Event-Driven Backtesting System (DRY RUN)...")
        n_sim = 1
        days = 60
        sample = 50 
        out_file = "logs/simulation_report_dry.csv"
    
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
    valid_subset = prepare_data(master_list, storage, sample_size=sample)
    
    # Run Monte Carlo
    runner = MonteCarloRunner(storage, valid_subset)
    
    logger.info(f"Running Monte Carlo Simulation ({n_sim} runs, {days} days)...")
    runner.run(n_simulations=n_sim, days_per_sim=days, output_file=out_file)
    
    # Final Report
    report = runner.get_report()
    print("\n--- Final Simulation Report ---")
    print(report)
    
    if not report.empty:
        # Save final timestamped or just overwrite
        pass # Already saved incrementally/final in run()

if __name__ == "__main__":
    main()
