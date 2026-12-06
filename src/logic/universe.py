
import pandas as pd
import numpy as np
from typing import Dict, Iterable, List, Optional, Tuple

from src.data.policy_snapshot import load_krx_tracking_labels, load_us_leveraged_inverse_denylist
from src.logic.universe_policy import is_leveraged_or_inverse_etf

# v1.16.1: align with Momentum — KR/HK/JP need only the FMS minimum (63 bars);
# US keeps ~200 bars because the SMA200 Finviz screen is mirrored locally.
MIN_BARS_BYPASS_MARKETS = 63
MIN_BARS_US = 200


class UniverseSimulator:
    """
    Replicates the 'Universe Regeneration' process for historical dates.
    US numeric gates mirror Momentum ``universe_utils`` local post-filter.
    """

    def __init__(
        self,
        storage_manager=None,
        tracking_labels: Optional[Dict[str, str]] = None,
        denylist: Optional[Iterable[str]] = None,
    ):
        self.storage = storage_manager
        self.tracking_labels: Dict[str, str] = (
            load_krx_tracking_labels() if tracking_labels is None else dict(tracking_labels)
        )
        self.denylist = (
            load_us_leveraged_inverse_denylist()
            if denylist is None
            else frozenset(str(s).strip().upper() for s in denylist)
        )
        # Per-(ticker, name) memo: the daily loop re-checks ~12k symbols per session.
        self._li_cache: Dict[Tuple[str, str], bool] = {}

    def is_leveraged_or_inverse(self, ticker: str, name: str = "") -> bool:
        """
        Momentum ``core.universe_policy.is_leveraged_or_inverse_etf`` verdict.

        Pure function of (ticker, name, injected labels/denylist), so memoizing
        per (ticker, name) does not change results. The legacy substring heuristic
        was removed in v1.17.0 (it falsely excluded INVH, LEVI, GPRO, PROK, FLEX, IMAX).
        """
        sym = str(ticker).strip()
        name_s = "" if name is None else str(name).strip()
        key = (sym, name_s)
        cached = self._li_cache.get(key)
        if cached is not None:
            return cached
        verdict = is_leveraged_or_inverse_etf(
            sym,
            name_s,
            tracking_label=self.tracking_labels.get(sym),
            denylist=self.denylist,
        )
        self._li_cache[key] = verdict
        return verdict

    def get_valid_universe(self, date: pd.Timestamp, available_symbols: List[str]) -> List[str]:
        """
        Filters the list of symbols for a specific date based on historical criteria.
        Returns the list of symbols that would have passed the screen on that date.
        """
        valid_symbols = []

        for ticker in available_symbols:
            if self.is_leveraged_or_inverse(ticker):
                continue

            df = self.storage.load_data(ticker)
            if df is None or df.empty:
                continue

            df = df.sort_index()

            if date not in df.index:
                try:
                    loc = df.index.get_indexer([date], method="pad")[0]
                    if loc == -1:
                        continue
                    found_date = df.index[loc]
                    if (date - found_date).days > 5:
                        continue
                    current_idx = loc
                except Exception:
                    continue
            else:
                current_idx = df.index.get_loc(date)

            # Bypass Finviz-style numeric screens for KR / HK / JP listings.
            # Momentum FREE Finviz-screens US only; KR/HK CSVs merge unscreened;
            # .T appears via watchlist/FX path without US $10/vol gates.
            # Only the FMS minimum history applies (Momentum has no 200-bar rule).
            u = str(ticker).upper()
            if u.endswith((".KS", ".KQ", ".HK", ".T")):
                if current_idx + 1 >= MIN_BARS_BYPASS_MARKETS:
                    valid_symbols.append(ticker)
                continue

            # US: SMA200 screen needs 200 bars of history.
            if current_idx < MIN_BARS_US:
                continue

            # Momentum local: Price >= $10
            close_price = float(df["Close"].iloc[current_idx])
            if close_price < 10.0:
                continue

            # Avg Volume >= 300k (63-day mean ≈ Finviz Average Volume)
            vol_slice = df["Volume"].iloc[current_idx - 62 : current_idx + 1]
            if len(vol_slice) < 63:
                continue
            avg_volume = float(vol_slice.mean())
            if avg_volume < 300000:
                continue

            # Perf Quarter > 0 (Finviz Quarter Up / LOCAL_PERF_QUARTER_GT)
            price_q_ago = float(df["Close"].iloc[current_idx - 63])
            perf_q = (close_price / price_q_ago) - 1.0
            if not (perf_q > 0.0):
                continue

            # Perf Half > 0 (Finviz Half Up / LOCAL_PERF_HALF_GT); ~126 trading days
            price_h_ago = float(df["Close"].iloc[current_idx - 126])
            perf_h = (close_price / price_h_ago) - 1.0
            if not (perf_h > 0.0):
                continue

            # Momentum local: Price / SMA >= 1.0 (equality passes)
            sma50 = float(df["Close"].iloc[current_idx - 49 : current_idx + 1].mean())
            if close_price < sma50:
                continue

            sma200 = float(df["Close"].iloc[current_idx - 199 : current_idx + 1].mean())
            if close_price < sma200:
                continue

            valid_symbols.append(ticker)

        return valid_symbols
