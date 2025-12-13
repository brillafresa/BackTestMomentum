
import time
import logging
import yfinance as yf
import pandas as pd
from typing import Optional, List, Dict, Union

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataFetcher:
    """
    Robust data fetcher for yfinance with exponential backoff and retry logic.
    """
    def __init__(self, max_retries: int = 20, initial_delay: float = 2.0):
        self.max_retries = max_retries
        self.initial_delay = initial_delay

    def fetch_history(self, ticker: str, period: str = "max", interval: str = "1d") -> pd.DataFrame:
        """
        Fetches historical data for a single ticker with retry logic.
        """
        delay = self.initial_delay
        
        for attempt in range(1, self.max_retries + 1):
            try:
                # yfinance download
                # auto_adjust=True to get OHLC adjusted
                # threads=False to avoid multi-threading issues in this loop if called externally in parallel
                df = yf.download(
                    ticker, 
                    period=period, 
                    interval=interval, 
                    auto_adjust=False, 
                    progress=False, 
                    threads=False
                )
                
                if df.empty:
                    # Could be invalid ticker or delisted. 
                    # We treat empty as "success" in fetching but "failed" in content.
                    # But if it's a network error, yfinance usually raises exception or prints error.
                    # Let's check columns.
                    logger.warning(f"Empty data for {ticker} on attempt {attempt}")
                    return pd.DataFrame()

                # Cleanup MultiIndex if present (common in new yf versions)
                if isinstance(df.columns, pd.MultiIndex):
                    # Check if ticker is in level 1
                    try:
                        df = df.xs(ticker, axis=1, level=1)
                    except KeyError:
                        pass # Might not be multi-index in the way we expect or single level
                
                # Check for basic columns
                if 'Close' not in df.columns and 'Adj Close' not in df.columns:
                     logger.warning(f"Missing price columns for {ticker} on attempt {attempt}")
                     return pd.DataFrame()

                return df

            except Exception as e:
                logger.warning(f"Error fetching {ticker}, attempt {attempt}/{self.max_retries}: {e}")
                
                # Check if it's a rate limit or connection error (simplified check)
                # In practice yfinance might just print errors, but we catch generic exceptions here.
                
                if attempt == self.max_retries:
                    logger.error(f"Failed to fetch {ticker} after {self.max_retries} attempts.")
                    return pd.DataFrame()
                
                time.sleep(delay)
                delay *= 2 # Exponential backoff
                
        return pd.DataFrame()

    def fetch_batch_history(self, tickers: List[str], period: str = "max", interval: str = "1d") -> Dict[str, pd.DataFrame]:
        """
        Fetches data for multiple tickers. 
        Note: yf.download is already threaded. 
        If we want strict individual control, we might iterate.
        But yf.download(list) is much faster.
        
        For this simplified version with strict retry requirements per ticker, 
        it might be safer to iterate or use yf chunking if we want to handle individual failures granularly.
        However, the user asked for strict retry if API fails.
        
        Let's implement a chunked approach where we try to download a chunk.
        """
        # For strict compliance with "Retry Logic for failed request", calling 
        # yf.download on a large list might partially fail.
        # To be safe and robust as requested, let's fetch individually or in small chunks
        # and handle retries at that level.
        
        results = {}
        for ticker in tickers:
            df = self.fetch_history(ticker, period, interval)
            if not df.empty:
                results[ticker] = df
        return results
