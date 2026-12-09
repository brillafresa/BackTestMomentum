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
OVERLAP_CALENDAR_DAYS = 14  # ~10 trading days overlap for split/dividend sanity check
OVERLAP_REL_TOL = 0.005     # 0.5% max relative diff on Close / Adj Close in overlap
BOUNDARY_JUMP_TOL = 0.50    # >50% 1-day jump across seam triggers full re-download
ADJ_RATIO_JUMP_TOL = 0.05   # >5% 1-day jump in Adj Close / Close ratio across seam


def _normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    out.index = out.index.normalize()
    out = out.sort_index()
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


def _needs_full_fallback(
    local: pd.DataFrame,
    new_df: pd.DataFrame,
    local_last: pd.Timestamp,
    *,
    rel_tol: float = OVERLAP_REL_TOL,
    boundary_jump_tol: float = BOUNDARY_JUMP_TOL,
) -> Optional[str]:
    """Return fallback reason if incremental tail conflicts with local history, else None."""
    loc_n = _normalize_frame(local)
    new_n = _normalize_frame(new_df)
    last_ts = pd.Timestamp(local_last).normalize()

    common = loc_n.index.intersection(new_n.index)
    if len(common) > 0:
        for col in ("Close", "Adj Close"):
            if col in loc_n.columns and col in new_n.columns:
                lv = pd.to_numeric(loc_n.loc[common, col], errors="coerce")
                nv = pd.to_numeric(new_n.loc[common, col], errors="coerce")
                valid = lv.notna() & nv.notna() & (lv.abs() > 1e-12)
                if valid.any():
                    rel_err = (nv[valid] - lv[valid]).abs() / lv[valid].abs()
                    max_err = float(rel_err.max())
                    if max_err > rel_tol:
                        return f"overlap_{col.lower().replace(' ', '_')}_mismatch(max_rel={max_err:.4f})"

        post = new_n[new_n.index > last_ts]
        if not post.empty and "Close" in loc_n.columns and "Close" in new_n.columns and last_ts in loc_n.index:
            prev_c = float(pd.to_numeric(loc_n.loc[last_ts, "Close"], errors="coerce"))
            first_c = float(pd.to_numeric(post["Close"].iloc[0], errors="coerce"))
            if pd.notna(prev_c) and pd.notna(first_c) and abs(prev_c) > 1e-12 and abs(first_c) > 1e-12:
                ret = abs(first_c / prev_c - 1.0)
                if ret > boundary_jump_tol and "Adj Close" in loc_n.columns and "Adj Close" in new_n.columns:
                    prev_adj = float(pd.to_numeric(loc_n.loc[last_ts, "Adj Close"], errors="coerce"))
                    first_adj = float(pd.to_numeric(post["Adj Close"].iloc[0], errors="coerce"))
                    if pd.notna(prev_adj) and pd.notna(first_adj):
                        prev_r = prev_adj / prev_c
                        first_r = first_adj / first_c
                        if abs(prev_r) > 1e-12 and abs(first_r / prev_r - 1.0) > ADJ_RATIO_JUMP_TOL:
                            return f"boundary_adj_ratio_jump(ret={ret:.4f})"
        return None

    # No overlapping bars returned: guard against unadjusted split across seam.
    post = new_n[new_n.index > last_ts]
    if not post.empty and "Close" in loc_n.columns and "Close" in new_n.columns and last_ts in loc_n.index:
        prev_c = float(pd.to_numeric(loc_n.loc[last_ts, "Close"], errors="coerce"))
        first_c = float(pd.to_numeric(post["Close"].iloc[0], errors="coerce"))
        if pd.notna(prev_c) and pd.notna(first_c) and abs(prev_c) > 1e-12:
            ret = abs(first_c / prev_c - 1.0)
            if ret > boundary_jump_tol:
                return f"boundary_jump_no_overlap(ret={ret:.4f})"
    return None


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
    overlap_calendar_days: int = OVERLAP_CALENDAR_DAYS,
    overlap_rel_tol: float = OVERLAP_REL_TOL,
    boundary_jump_tol: float = BOUNDARY_JUMP_TOL,
) -> str:
    """
    Ensure local parquet covers through ``needed_end`` (business-day aware).

    Case B requests an overlapping tail (``overlap_calendar_days`` before
    ``local_last``) and verifies ``Close`` / ``Adj Close`` continuity. If a
    retroactive split/dividend adjustment or abnormal seam jump is detected,
    falls back to a full-history re-download (``"full_fallback"``).

    Returns one of: ``"full"``, ``"full_fallback"``, ``"incremental"``, ``"skip"``, ``"missing"``.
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

    # Case B — incremental tail with overlap window for split/dividend continuity check
    local_first = pd.Timestamp(pd.to_datetime(local.index).min()).normalize()
    overlap_start = (local_last - pd.Timedelta(days=max(int(overlap_calendar_days), 0))).normalize()
    start = max(local_first, overlap_start)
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

    fallback_reason = _needs_full_fallback(
        local,
        new_df,
        local_last,
        rel_tol=overlap_rel_tol,
        boundary_jump_tol=boundary_jump_tol,
    )
    if fallback_reason is not None:
        logger.warning(
            "Case B seam conflict for %s (%s); falling back to full %s re-download",
            ticker,
            fallback_reason,
            full_period,
        )
        full_df = fetcher.fetch_history(ticker, period=full_period)
        if full_df is None or full_df.empty:
            logger.warning(
                "Case B full fallback empty for %s; preserving existing local parquet",
                ticker,
            )
            return "skip"
        storage.save_data(ticker, full_df)
        return "full_fallback"

    new_last = last_bar_date(new_df)
    if new_last is None or new_last <= local_last:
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
    counts = {"full": 0, "full_fallback": 0, "incremental": 0, "skip": 0, "missing": 0}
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
        "ensure_universe done n=%s full=%s full_fallback=%s incremental=%s skip=%s missing=%s",
        len(tickers),
        counts["full"],
        counts["full_fallback"],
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
