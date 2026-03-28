"""
FX series for FMS parity with the Momentum project (``analysis_utils``).

US-listed symbols use USD prices multiplied by USDKRW (``KRW=X``).
Japan (``.T``) uses JPY prices multiplied by JPYKRW = USDKRW / USDJPY (``JPY=X``).
Korean tickers are already in KRW from yfinance.

Cached once per process to avoid repeated downloads during Monte Carlo batches.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import pandas as pd

from src.data.fetcher import DataFetcher

logger = logging.getLogger(__name__)

_cached: Optional[Tuple[Optional[pd.Series], Optional[pd.Series]]] = None


def load_fx_for_fms() -> Tuple[Optional[pd.Series], Optional[pd.Series]]:
    """
    Returns (usdkrw_series, jpykrw_series) indexed by date.
    Either may be None if download fails; FMS then falls back to local currency.
    """
    global _cached
    if _cached is not None:
        return _cached

    fetcher = DataFetcher()
    usdkrw_s: Optional[pd.Series] = None
    jpykrw_s: Optional[pd.Series] = None
    try:
        krw_df = fetcher.fetch_history("KRW=X", period="10y")
        if not krw_df.empty:
            col = "Adj Close" if "Adj Close" in krw_df.columns else "Close"
            usdkrw_s = krw_df[col].astype(float).copy()
            usdkrw_s.index = pd.to_datetime(usdkrw_s.index)

        jpy_df = fetcher.fetch_history("JPY=X", period="10y")
        if not jpy_df.empty and usdkrw_s is not None:
            colj = "Adj Close" if "Adj Close" in jpy_df.columns else "Close"
            usdjpy = jpy_df[colj].astype(float).copy()
            usdjpy.index = pd.to_datetime(usdjpy.index)
            idx = usdkrw_s.index.union(usdjpy.index)
            u1 = usdkrw_s.reindex(idx).ffill().bfill()
            u2 = usdjpy.reindex(idx).ffill().bfill()
            jpykrw_s = (u1 / u2).dropna()
    except Exception as e:
        logger.warning("FX load for FMS failed (%s); FMS uses local currency for non-KRW symbols.", e)

    _cached = (usdkrw_s, jpykrw_s)
    return _cached
