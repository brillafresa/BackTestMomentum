
import os
import pandas as pd
from typing import Optional, Dict

class StorageManager:
    """
    Manages local storage of historical data using Parquet.
    """
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self._cache: Dict[str, pd.DataFrame] = {}
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            
    def get_file_path(self, ticker: str) -> str:
        # Sanitize ticker (e.g., replace ^ with nothing or special handling)
        safe_ticker = ticker.replace("^", "_").replace("=", "_")
        return os.path.join(self.data_dir, f"{safe_ticker}.parquet")

    def save_data(self, ticker: str, df: pd.DataFrame):
        if df.empty:
            return
        path = self.get_file_path(ticker)
        # Ensure index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
             df.index = pd.to_datetime(df.index)
        
        # Update cache
        self._cache[ticker] = df
        
        # Use simple parquet save
        df.to_parquet(path, compression='snappy')

    def load_data(self, ticker: str) -> Optional[pd.DataFrame]:
        # Check cache first
        if ticker in self._cache:
            return self._cache[ticker]

        path = self.get_file_path(ticker)
        if os.path.exists(path):
            try:
                df = pd.read_parquet(path)
                self._cache[ticker] = df
                return df
            except Exception:
                return None
        return None

    def exists(self, ticker: str) -> bool:
        return os.path.exists(self.get_file_path(ticker))
