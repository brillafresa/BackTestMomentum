
import os
import pandas as pd
from typing import List, Set

class SymbolLoader:
    """
    Aggregates symbols from various CSV sources to create a Master List.
    """
    def __init__(self, base_path: str = "."):
        self.base_path = base_path

    def load_csv_symbols(self, filename: str, column: str = "Symbol") -> Set[str]:
        path = os.path.join(self.base_path, filename)
        if not os.path.exists(path):
            return set()
        
        try:
            df = pd.read_csv(path)
            if column in df.columns:
                return set(df[column].astype(str).tolist())
        except Exception as e:
            print(f"Error loading {path}: {e}")
        return set()

    def get_master_list(self) -> List[str]:
        """
        Master ticker pool: ``universe/screened_universe.csv`` (US, e.g. from NASDAQ Trader
        via ``python -m src.data.us_listed_universe``) plus ``universe/korean_universe.csv``.
        Daily tradable sets are computed in ``UniverseSimulator``, not by these CSVs alone.
        """
        # Union of all sources
        symbols = set()
        
        # Add sources as requested
        symbols.update(self.load_csv_symbols("universe/screened_universe.csv"))
        symbols.update(self.load_csv_symbols("universe/korean_universe.csv"))
        # Note: watchlist_free.csv is excluded.

        
        return sorted(list(symbols))
