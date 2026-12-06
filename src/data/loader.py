
import os
import pandas as pd
from typing import Dict, Iterable, List, Optional, Set

from src.data.policy_snapshot import load_krx_tracking_labels, load_us_leveraged_inverse_denylist
from src.logic.universe_policy import filter_leveraged_or_inverse

UNIVERSE_FILES = (
    "universe/screened_universe.csv",
    "universe/korean_universe.csv",
    "universe/hongkong_universe.csv",
)


class SymbolLoader:
    """
    Aggregates symbols from various CSV sources to create a Master List.

    Leveraged / inverse ETFs are removed here with the Momentum policy
    (``core.universe_policy``, v1.17.0). ``tracking_labels`` / ``denylist`` are
    injectable; ``None`` reads ``policy_data/`` under ``base_path``.
    """
    def __init__(
        self,
        base_path: str = ".",
        tracking_labels: Optional[Dict[str, str]] = None,
        denylist: Optional[Iterable[str]] = None,
    ):
        self.base_path = base_path
        krx_path = os.path.join(base_path, "policy_data", "krx_etf_tracking_multiple.csv")
        us_path = os.path.join(base_path, "policy_data", "us_leveraged_inverse_etfs.csv")
        self.tracking_labels: Dict[str, str] = (
            load_krx_tracking_labels(krx_path) if tracking_labels is None else dict(tracking_labels)
        )
        self.denylist = (
            load_us_leveraged_inverse_denylist(us_path)
            if denylist is None
            else frozenset(str(s).strip().upper() for s in denylist)
        )
        # Symbols removed by the policy in the last ``get_master_list`` call.
        self.excluded: List[str] = []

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

    def _load_universe_frame(self, filename: str) -> Optional[pd.DataFrame]:
        path = os.path.join(self.base_path, filename)
        if not os.path.exists(path):
            return None
        try:
            return pd.read_csv(path, dtype=str)
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return None

    def get_master_list(self) -> List[str]:
        """
        Master ticker pool: US ``screened_universe.csv`` + ``korean_universe.csv``
        + ``hongkong_universe.csv`` (Momentum FREE merge order analogue), with
        leveraged / inverse rows removed by the Momentum policy.

        Daily tradable sets are computed in ``UniverseSimulator``.
        """
        symbols: Set[str] = set()
        self.excluded = []
        for filename in UNIVERSE_FILES:
            df = self._load_universe_frame(filename)
            if df is None or "Symbol" not in df.columns:
                continue
            kept, excluded = filter_leveraged_or_inverse(
                df,
                symbol_col="Symbol",
                name_col="Name",
                tracking_labels=self.tracking_labels,
                denylist=self.denylist,
            )
            self.excluded.extend(excluded)
            symbols.update(kept["Symbol"].astype(str).str.strip().tolist())
        if self.excluded:
            print(f"[policy] leveraged/inverse excluded from master list: {len(self.excluded)}")
        return sorted(symbols)
