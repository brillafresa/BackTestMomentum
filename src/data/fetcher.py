
import time
import logging
from typing import Optional, Union

import yfinance as yf
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DateLike = Union[str, pd.Timestamp]


class DataFetcher:
    """
    Robust data fetcher for yfinance with exponential backoff and retry logic.
    """
    def __init__(self, max_retries: int = 20, initial_delay: float = 2.0):
        self.max_retries = max_retries
        self.initial_delay = initial_delay

    def fetch_history(
        self,
        ticker: str,
        period: str = "max",
        interval: str = "1d",
        start: Optional[DateLike] = None,
        end: Optional[DateLike] = None,
    ) -> pd.DataFrame:
        """
        Fetches historical data for a single ticker with retry logic.

        When ``start`` and/or ``end`` are set, they are passed to yfinance and
        ``period`` is ignored (range mode for incremental updates).
        """
        delay = self.initial_delay
        use_range = start is not None or end is not None
        
        for attempt in range(1, self.max_retries + 1):
            try:
                # yfinance download
                # auto_adjust=False to keep Adj Close separate (parquet format parity)
                # threads=False to avoid multi-threading issues in this loop if called externally in parallel
                kwargs = {
                    "interval": interval,
                    "auto_adjust": False,
                    "progress": False,
                    "threads": False,
                }
                if use_range:
                    if start is not None:
                        kwargs["start"] = (
                            pd.Timestamp(start).strftime("%Y-%m-%d")
                            if not isinstance(start, str)
                            else start
                        )
                    if end is not None:
                        kwargs["end"] = (
                            pd.Timestamp(end).strftime("%Y-%m-%d")
                            if not isinstance(end, str)
                            else end
                        )
                else:
                    kwargs["period"] = period

                df = yf.download(ticker, **kwargs)
                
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
