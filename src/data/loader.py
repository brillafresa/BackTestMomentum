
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
        Returns a unique list of all symbols from screened_universe, korean_universe, etc.
        """
        # Union of all sources
        symbols = set()
        
        # Add sources as requested
        symbols.update(self.load_csv_symbols("universe/screened_universe.csv"))
        symbols.update(self.load_csv_symbols("universe/korean_universe.csv"))
        symbols.update(self.load_csv_symbols("universe/watchlist_free.csv"))
        
        return sorted(list(symbols))
