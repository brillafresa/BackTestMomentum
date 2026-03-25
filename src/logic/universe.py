
import pandas as pd
import numpy as np
import re
from typing import List, Dict, Optional

class UniverseSimulator:
    """
    Replicates the 'Universe Regeneration' process for historical dates.
    """
    def __init__(self, storage_manager=None):
        self.storage = storage_manager

    def is_leveraged_or_inverse(self, ticker: str) -> bool:
        """
        Static check for leveraged/inverse ETFs.
        Reused from universe_utils.py
        """
        ticker_upper = str(ticker).upper().strip()
        
        leverage_keywords = ['LEVERAGE', 'LEVERAGED', 'LEV', 'INVERSE', 'INV', 'SHORT', 'BEAR', 'ULTRA', 'PRO', 'BULL']
        numeric_leverage_pattern = r'\d+[Xx]'
        known_leverage_patterns = ['LLYX', 'SMST', 'GGLL', 'GOOX', 'TQQQ', 'SQQQ', 'SOXL', 'SOXS', 'UPRO', 'SPXU', 'UDOW', 'SDOW']

        if ticker_upper in known_leverage_patterns:
            return True
        if re.search(numeric_leverage_pattern, ticker_upper):
            return True
        for keyword in leverage_keywords:
            if keyword in ticker_upper:
                return True
        if len(ticker_upper) >= 4 and ticker_upper.endswith('X'):
             if ticker_upper[:3].isalpha() and ticker_upper[:3].isupper():
                 return True
        return False

    def get_valid_universe(self, date: pd.Timestamp, available_symbols: List[str]) -> List[str]:
        """
        Filters the list of symbols for a specific date based on historical criteria.
        Returns the list of symbols that would have passed the screen on that date.
        """
        valid_symbols = []
        
        # We need to process in batches or individually. 
        # Since we have storage_manager, we can load data for each symbol.
        # Ideally, we load data once and cache it in memory if RAM permits, 
        # or we accept the I/O cost. For 8000 symbols, loading all into RAM might be heavy (8000 * 2MB ~ 16GB).
        # We might need to iterate.
        
        for ticker in available_symbols:
            # 1. Static Filter
            if self.is_leveraged_or_inverse(ticker):
                continue

            # 2. Load Data
            df = self.storage.load_data(ticker)
            if df is None or df.empty:
                continue

            # Ensure sorted
            df = df.sort_index()
            
            # Slice up to date
            # We need data UP TO 'date' (inclusive or exclusive?) 
            # If we run simulation "on date", we only know Close of 'date' after market close.
            # Usually screener runs after close for next day's open.
            # So if current simulation time is 'date' (end of day), we use data up to 'date'.
            
            # Find the location of 'date'
            if date not in df.index:
                # If date is missing (holiday, or not listed yet), look for nearest preceding
                try:
                    loc = df.index.get_indexer([date], method='pad')[0]
                    if loc == -1: # Date is before start of data
                        continue
                    # Check if the found date is too old (e.g. > 5 days ago), then ignore
                    found_date = df.index[loc]
                    if (date - found_date).days > 5:
                        continue
                    current_idx = loc
                except Exception:
                    continue
            else:
                current_idx = df.index.get_loc(date)

            # We need enough history for SMA200
            if current_idx < 200:
                continue

            # Bypass strict Finviz screening for Korean universe
            if str(ticker).upper().endswith('.KS') or str(ticker).upper().endswith('.KQ'):
                valid_symbols.append(ticker)
                continue

            # 3. Dynamic Filters
            # Calculate metrics at 'current_idx'
            
            # Price > $10
            close_price = df['Close'].iloc[current_idx]
            if close_price < 10.0:
                continue

            # Avg Volume > 300k (using 63-day / 3-month average to approx Finviz 'Average Volume')
            # volume slice: [current_idx-62 : current_idx+1]
            vol_slice = df['Volume'].iloc[current_idx-62 : current_idx+1]
            if len(vol_slice) < 63:
                continue
            avg_volume = vol_slice.mean()
            if avg_volume < 300000:
                continue

            # Perf Quarter > 0% (>= 0.0) approx 63 days
            price_q_ago = df['Close'].iloc[current_idx-63]
            perf_q = (close_price / price_q_ago) - 1.0
            if perf_q < 0.0:
                continue

            # Perf Half > 0% (>= 0.0) approx 126 days
            price_h_ago = df['Close'].iloc[current_idx-126]
            perf_h = (close_price / price_h_ago) - 1.0
            if perf_h < 0.0:
                continue

            # Price > SMA50
            sma50_slice = df['Close'].iloc[current_idx-49 : current_idx+1]
            sma50 = sma50_slice.mean()
            if close_price <= sma50:
                continue

            # Price > SMA200
            sma200_slice = df['Close'].iloc[current_idx-199 : current_idx+1]
            sma200 = sma200_slice.mean()
            if close_price <= sma200:
                continue

            # If all passed
            valid_symbols.append(ticker)

        return valid_symbols
