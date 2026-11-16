"""Local-currency → KRW helpers for cash, sizing, and valuation."""

from __future__ import annotations

from typing import Optional

import pandas as pd


def symbol_region(ticker: str) -> str:
    u = str(ticker).upper().strip()
    if u.endswith(".KS") or u.endswith(".KQ"):
        return "KOR"
    if u.endswith(".HK"):
        return "HKG"
    if u.endswith(".T"):
        return "JPN"
    return "USA"


def fx_rate_to_krw(
    ticker: str,
    asof: pd.Timestamp,
    fx_usdkrw: Optional[pd.Series] = None,
    fx_jpykrw: Optional[pd.Series] = None,
    fx_hkdkrw: Optional[pd.Series] = None,
) -> float:
    """
    Multiplier converting 1 unit of the ticker's listing currency into KRW.

    Uses as-of ``ffill`` on the FX series. Korea tickers return 1.0.
    If the needed FX series is missing, returns 1.0 (same fallback as FMS).
    """
    region = symbol_region(ticker)
    if region == "KOR":
        return 1.0

    series: Optional[pd.Series]
    if region == "USA":
        series = fx_usdkrw
    elif region == "JPN":
        series = fx_jpykrw
    elif region == "HKG":
        series = fx_hkdkrw
    else:
        series = fx_usdkrw

    if series is None or series.empty:
        # Decision-path fallback (FMS/strategy marks). Fill path must refuse
        # foreign 1:1 sizing via Backtester when the FX series was never loaded.
        return 1.0

    asof = pd.Timestamp(asof)
    try:
        idx = series.index.get_indexer([asof], method="ffill")[0]
    except Exception:
        return 1.0
    if idx < 0:
        return 1.0
    rate = float(series.iloc[idx])
    if rate != rate or rate <= 0:  # NaN check
        return 1.0
    return rate


def fx_series_ready_for_ticker(
    ticker: str,
    fx_usdkrw: Optional[pd.Series],
    fx_jpykrw: Optional[pd.Series],
    fx_hkdkrw: Optional[pd.Series],
) -> bool:
    """False when a non-KR fill would silently use the 1.0 fallback."""
    region = symbol_region(ticker)
    if region == "KOR":
        return True
    if region == "USA":
        return fx_usdkrw is not None and not fx_usdkrw.empty
    if region == "JPN":
        return fx_jpykrw is not None and not fx_jpykrw.empty
    if region == "HKG":
        return fx_hkdkrw is not None and not fx_hkdkrw.empty
    return fx_usdkrw is not None and not fx_usdkrw.empty


def local_to_krw(
    ticker: str,
    local_amount: float,
    asof: pd.Timestamp,
    fx_usdkrw: Optional[pd.Series] = None,
    fx_jpykrw: Optional[pd.Series] = None,
    fx_hkdkrw: Optional[pd.Series] = None,
) -> float:
    return float(local_amount) * fx_rate_to_krw(
        ticker, asof, fx_usdkrw, fx_jpykrw, fx_hkdkrw
    )


def has_bar_on(df: Optional[pd.DataFrame], date: pd.Timestamp) -> bool:
    """True when ``date`` is an actual session row in ``df`` (market open)."""
    if df is None or df.empty:
        return False
    date = pd.Timestamp(date).normalize()
    idx = pd.DatetimeIndex(df.index).normalize()
    return bool((idx == date).any())
