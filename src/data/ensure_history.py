"""
Incremental OHLCV parquet ensure (Case A / B / C).

Used by ``prepare_data`` when fetch is enabled. Harnesses inject a mock fetcher;
production uses ``DataFetcher``.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, List, Optional, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

FULL_PERIOD_DEFAULT = "10y"


def last_bar_date(df: Optional[pd.DataFrame]) -> Optional[pd.Timestamp]:
    if df is None or getattr(df, "empty", True):
        return None
    idx = pd.to_datetime(df.index)
    if len(idx) == 0:
        return None
    return pd.Timestamp(idx.max()).normalize()


def last_bday_on_or_before(ts: pd.Timestamp) -> pd.Timestamp:
    """Previous business day on or before ``ts`` (weekday calendar)."""
    t = pd.Timestamp(ts).normalize()
    # Weekend → previous Friday (BDay(0) rolls forward on some pandas builds).
    while t.weekday() >= 5:
        t = t - pd.Timedelta(days=1)
    return t.normalize()


def needed_end_ts(value: Optional[pd.Timestamp] = None) -> pd.Timestamp:
    if value is None:
        return pd.Timestamp.today().normalize()
    return pd.Timestamp(value).normalize()


def merge_ohlcv(existing: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    """Concat, sort by index, drop duplicate dates (keep last). Preserve columns."""
    if existing is None or existing.empty:
        out = new_df.copy()
    elif new_df is None or new_df.empty:
        out = existing.copy()
    else:
        out = pd.concat([existing, new_df], axis=0)
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def ensure_ticker_history(
    storage: Any,
    fetcher: Any,
    ticker: str,
    needed_end: pd.Timestamp,
    *,
    full_period: str = FULL_PERIOD_DEFAULT,
    market_last: Optional[pd.Timestamp] = None,
) -> str:
    """
    Ensure local parquet covers through ``needed_end`` (business-day aware).

    Returns one of: ``\"full\"``, ``\"incremental\"``, ``\"skip\"``, ``\"missing\"``.
    """
    target = last_bday_on_or_before(needed_end_ts(needed_end))
    mkt = (
        last_bday_on_or_before(market_last)
        if market_last is not None
        else None
    )
    # Cap target by known market last when provided (delisted / no newer sessions).
    effective_target = target
    if mkt is not None and mkt < effective_target:
        effective_target = mkt

    local = storage.load_data(ticker) if hasattr(storage, "load_data") else None
    local_last = last_bar_date(local)

    if local_last is not None and local_last >= effective_target:
        return "skip"

    if local is None or local.empty:
        # Case A — full download
        df = fetcher.fetch_history(ticker, period=full_period)
        if df is None or df.empty:
            logger.warning("Case A fetch empty for %s", ticker)
            return "missing"
        storage.save_data(ticker, df)
        return "full"

    # Case B — incremental tail
    start = (local_last + pd.Timedelta(days=1)).normalize()
    # yfinance ``end`` is exclusive; add one calendar day past target
    end_excl = (effective_target + pd.Timedelta(days=1)).normalize()
    if start >= end_excl:
        return "skip"

    new_df = fetcher.fetch_history(ticker, start=start, end=end_excl)
    if new_df is None or new_df.empty:
        logger.info(
            "Case B empty incremental for %s (local_last=%s target=%s); keeping local",
            ticker,
            local_last.date(),
            effective_target.date(),
        )
        return "skip"

    merged = merge_ohlcv(local, new_df)
    storage.save_data(ticker, merged)
    return "incremental"


def ensure_universe(
    storage: Any,
    fetcher: Any,
    tickers: Sequence[str],
    needed_end: pd.Timestamp,
    *,
    full_period: str = FULL_PERIOD_DEFAULT,
    market_last: Optional[pd.Timestamp] = None,
    progress_every: int = 50,
) -> List[str]:
    """
    Ensure each ticker; return symbols that exist in storage afterward.
    """
    target = needed_end_ts(needed_end)
    seen = []
    counts = {"full": 0, "incremental": 0, "skip": 0, "missing": 0}
    for i, ticker in enumerate(tickers):
        status = ensure_ticker_history(
            storage,
            fetcher,
            ticker,
            target,
            full_period=full_period,
            market_last=market_last,
        )
        counts[status] = counts.get(status, 0) + 1
        if progress_every and (i + 1) % progress_every == 0:
            logger.info(
                "ensure_universe progress %s/%s %s",
                i + 1,
                len(tickers),
                counts,
            )
        if storage.exists(ticker):
            seen.append(ticker)
    logger.info(
        "ensure_universe done n=%s full=%s incremental=%s skip=%s missing=%s",
        len(tickers),
        counts["full"],
        counts["incremental"],
        counts["skip"],
        counts["missing"],
    )
    return seen


def market_last_from_storage(
    storage: Any, ref_tickers: Iterable[str]
) -> Optional[pd.Timestamp]:
    """Earliest last-bar among available reference tickers (conservative)."""
    lasts: List[pd.Timestamp] = []
    for t in ref_tickers:
        df = storage.load_data(t) if hasattr(storage, "load_data") else None
        last = last_bar_date(df)
        if last is not None:
            lasts.append(last)
    if not lasts:
        return None
    return min(lasts)
