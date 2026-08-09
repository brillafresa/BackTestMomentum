"""
FX series for FMS parity with the Momentum project (``analysis_utils.download_fx``).

- US: USD × USDKRW (``KRW=X``)
- Japan (``.T``): JPY × JPYKRW = USDKRW / USDJPY (``JPY=X``)
- Hong Kong (``.HK``): HKD × HKDKRW = USDKRW / HKDUSD (``HKD=X``)
- Korea: already KRW

Cached once per process. Align with ffill only (no bfill) when composing crosses.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import pandas as pd

from src.data.fetcher import DataFetcher

logger = logging.getLogger(__name__)

_cached: Optional[
    Tuple[Optional[pd.Series], Optional[pd.Series], Optional[pd.Series]]
] = None


def load_fx_for_fms() -> Tuple[
    Optional[pd.Series], Optional[pd.Series], Optional[pd.Series]
]:
    """
    Returns (usdkrw, jpykrw, hkdkrw) indexed by date.
    Any may be None if download fails; FMS then falls back to local currency.
    """
    global _cached
    if _cached is not None:
        return _cached

    fetcher = DataFetcher()
    usdkrw_s: Optional[pd.Series] = None
    jpykrw_s: Optional[pd.Series] = None
    hkdkrw_s: Optional[pd.Series] = None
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
            u1 = usdkrw_s.reindex(idx).ffill()
            u2 = usdjpy.reindex(idx).ffill()
            jpykrw_s = (u1 / u2).dropna()

        hkd_df = fetcher.fetch_history("HKD=X", period="10y")
        if not hkd_df.empty and usdkrw_s is not None:
            colh = "Adj Close" if "Adj Close" in hkd_df.columns else "Close"
            hkdusd = hkd_df[colh].astype(float).copy()
            hkdusd.index = pd.to_datetime(hkdusd.index)
            idx = usdkrw_s.index.union(hkdusd.index)
            u1 = usdkrw_s.reindex(idx).ffill()
            u3 = hkdusd.reindex(idx).ffill()
            hkdkrw_s = (u1 / u3).dropna()
    except Exception as e:
        logger.warning(
            "FX load for FMS failed (%s); FMS uses local currency for non-KRW symbols.",
            e,
        )

    _cached = (usdkrw_s, jpykrw_s, hkdkrw_s)
    return _cached
