"""
Harness: incremental parquet ensure (Case A / B / C).

Purpose
-------
Prove ``src.data.ensure_history`` branches without network:
  - Case A: missing parquet → full ``period`` download + save
  - Case B: stale last bar → ``start``/``end`` fetch, merge, dedupe
  - Case C: local covers needed_end (or market_last) → skip
  - Empty incremental must not overwrite local bars

How to run
----------
From repo root::

    python -m pytest tests/test_ensure_history.py -q

Uses ``MockFetcher`` + tmp ``StorageManager`` only (no ``DataFetcher`` / yfinance).
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import pytest

from src.data.ensure_history import (
    ensure_ticker_history,
    ensure_universe,
    last_bar_date,
    last_bday_on_or_before,
    merge_ohlcv,
)
from src.data.storage import StorageManager


def _ohlcv(start: str, periods: int, close0: float = 100.0) -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=periods)
    closes = [close0 + i for i in range(periods)]
    return pd.DataFrame(
        {
            "Open": closes,
            "High": [c + 1 for c in closes],
            "Low": [c - 1 for c in closes],
            "Close": closes,
            "Adj Close": closes,
            "Volume": [1_000] * periods,
        },
        index=idx,
    )


class MockFetcher:
    """Records calls; returns canned frames by mode."""

    def __init__(
        self,
        full: Optional[pd.DataFrame] = None,
        incremental: Optional[pd.DataFrame] = None,
    ):
        self.full = full if full is not None else pd.DataFrame()
        self.incremental = incremental if incremental is not None else pd.DataFrame()
        self.calls = []

    def fetch_history(self, ticker, period="max", interval="1d", start=None, end=None):
        self.calls.append(
            {"ticker": ticker, "period": period, "start": start, "end": end}
        )
        if start is not None or end is not None:
            return self.incremental.copy() if not self.incremental.empty else pd.DataFrame()
        return self.full.copy() if not self.full.empty else pd.DataFrame()


def test_case_a_full_download_when_missing(tmp_path):
    storage = StorageManager(data_dir=str(tmp_path / "data"))
    full = _ohlcv("2024-01-02", 10)
    fetcher = MockFetcher(full=full)
    status = ensure_ticker_history(
        storage, fetcher, "AAA", pd.Timestamp("2024-01-15")
    )
    assert status == "full"
    assert storage.exists("AAA")
    loaded = storage.load_data("AAA")
    assert list(loaded.columns) == list(full.columns)
    assert last_bar_date(loaded) == last_bar_date(full)
    assert fetcher.calls[0]["start"] is None
    assert fetcher.calls[0]["period"] == "10y"


def test_case_c_skip_when_local_covers_needed_end(tmp_path):
    storage = StorageManager(data_dir=str(tmp_path / "data"))
    local = _ohlcv("2024-01-02", 20)  # through ~ Jan 29
    storage.save_data("BBB", local)
    fetcher = MockFetcher(full=_ohlcv("2024-01-02", 30))
    status = ensure_ticker_history(
        storage, fetcher, "BBB", pd.Timestamp("2024-01-10")
    )
    assert status == "skip"
    assert fetcher.calls == []


def test_case_b_incremental_merge(tmp_path):
    storage = StorageManager(data_dir=str(tmp_path / "data"))
    full_series = _ohlcv("2024-01-02", 10, close0=100.0)
    local = full_series.iloc[:5]  # first 5 bdays
    storage.save_data("CCC", local)
    local_last = last_bar_date(local)
    # Overlapping tail (last 3 bars of local + 5 new bars) with continuous prices
    new = full_series.iloc[2:]
    fetcher = MockFetcher(incremental=new)
    needed = last_bar_date(new)
    status = ensure_ticker_history(storage, fetcher, "CCC", needed)
    assert status == "incremental"
    assert fetcher.calls[0]["start"] is not None
    assert fetcher.calls[0]["start"] <= local_last  # overlap window requested
    assert fetcher.calls[0]["end"] is not None
    merged = storage.load_data("CCC")
    assert last_bar_date(merged) == needed
    assert "Adj Close" in merged.columns
    assert len(merged) == len(full_series)


def test_case_b_overlap_close_mismatch_triggers_full_fallback(tmp_path):
    """Retroactive reverse-split (10x Close diff in overlap) forces full re-download."""
    storage = StorageManager(data_dir=str(tmp_path / "data"))
    local = _ohlcv("2024-01-02", 10, close0=1.0)
    storage.save_data("SPLT", local)
    local_last = last_bar_date(local)

    # Full history adjusted 10x after 1-for-10 reverse split
    full_adj = _ohlcv("2024-01-02", 15, close0=10.0)
    inc_adj = full_adj.iloc[5:]  # overlaps local's last 5 bars with 10x price
    fetcher = MockFetcher(full=full_adj, incremental=inc_adj)

    status = ensure_ticker_history(storage, fetcher, "SPLT", last_bar_date(full_adj))
    assert status == "full_fallback"
    assert len(fetcher.calls) == 2
    assert fetcher.calls[0]["start"] is not None
    assert fetcher.calls[1]["start"] is None
    assert fetcher.calls[1]["period"] == "10y"
    saved = storage.load_data("SPLT")
    pd.testing.assert_frame_equal(saved, full_adj, check_freq=False)


def test_case_b_overlap_adj_close_mismatch_triggers_full_fallback(tmp_path):
    """Retroactive dividend adjustment (>0.5% Adj Close diff in overlap) triggers full fallback."""
    storage = StorageManager(data_dir=str(tmp_path / "data"))
    full_raw = _ohlcv("2024-01-02", 15, close0=100.0)
    local = full_raw.iloc[:10].copy()
    storage.save_data("DIVX", local)

    # Same Close, but Adj Close shifted down 3% retroactively
    full_adj = full_raw.copy()
    full_adj["Adj Close"] = full_adj["Adj Close"] * 0.97
    inc_adj = full_adj.iloc[5:].copy()
    fetcher = MockFetcher(full=full_adj, incremental=inc_adj)

    status = ensure_ticker_history(storage, fetcher, "DIVX", last_bar_date(full_adj))
    assert status == "full_fallback"
    assert len(fetcher.calls) == 2
    saved = storage.load_data("DIVX")
    pd.testing.assert_frame_equal(saved, full_adj, check_freq=False)


def test_case_b_boundary_jump_without_overlap_triggers_full_fallback(tmp_path):
    """When fetcher returns no overlapping bars and seam jumps >50%, fall back to full."""
    storage = StorageManager(data_dir=str(tmp_path / "data"))
    local = _ohlcv("2024-01-02", 5, close0=10.0)  # ends at 14.0
    storage.save_data("JUMP", local)
    local_last = last_bar_date(local)

    # Disjoint tail jumping 10x (+900%) across seam
    inc_jump = _ohlcv(
        (local_last + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), 5, close0=140.0
    )
    full_clean = _ohlcv("2024-01-02", 10, close0=100.0)
    fetcher = MockFetcher(full=full_clean, incremental=inc_jump)

    status = ensure_ticker_history(storage, fetcher, "JUMP", last_bar_date(inc_jump))
    assert status == "full_fallback"
    assert len(fetcher.calls) == 2
    saved = storage.load_data("JUMP")
    pd.testing.assert_frame_equal(saved, full_clean, check_freq=False)


def test_case_b_full_fallback_empty_preserves_local(tmp_path):
    """If fallback full download returns empty, existing local parquet must remain intact."""
    storage = StorageManager(data_dir=str(tmp_path / "data"))
    local = _ohlcv("2024-01-02", 10, close0=1.0)
    storage.save_data("SAFE", local)
    before = storage.load_data("SAFE").copy()

    inc_conflict = _ohlcv("2024-01-09", 10, close0=10.0)
    fetcher = MockFetcher(full=pd.DataFrame(), incremental=inc_conflict)

    status = ensure_ticker_history(storage, fetcher, "SAFE", last_bar_date(inc_conflict))
    assert status == "skip"
    assert len(fetcher.calls) == 2
    after = storage.load_data("SAFE")
    pd.testing.assert_frame_equal(before, after)


def test_case_b_empty_incremental_keeps_local(tmp_path):
    storage = StorageManager(data_dir=str(tmp_path / "data"))
    local = _ohlcv("2024-01-02", 5)
    storage.save_data("DDD", local)
    before = storage.load_data("DDD").copy()
    fetcher = MockFetcher(incremental=pd.DataFrame())
    status = ensure_ticker_history(
        storage, fetcher, "DDD", pd.Timestamp("2024-06-01")
    )
    assert status == "skip"
    after = storage.load_data("DDD")
    pd.testing.assert_frame_equal(before, after)


def test_market_last_caps_stale_delisted(tmp_path):
    """If local already at market_last, skip even when needed_end is far ahead."""
    storage = StorageManager(data_dir=str(tmp_path / "data"))
    local = _ohlcv("2020-01-02", 5)
    storage.save_data("EEE", local)
    mkt = last_bar_date(local)
    fetcher = MockFetcher(incremental=_ohlcv("2024-01-02", 3))
    status = ensure_ticker_history(
        storage,
        fetcher,
        "EEE",
        pd.Timestamp("2024-12-01"),
        market_last=mkt,
    )
    assert status == "skip"
    assert fetcher.calls == []


def test_reference_ensure_without_market_last_extends_stale_cache(tmp_path):
    """
    Regression: capping to market_last==local_last must not block REFERENCE refresh.
    (That bug left bounds.last stuck e.g. 2026-08-25 while UI end was today.)
    """
    storage = StorageManager(data_dir=str(tmp_path / "data"))
    full_voo = _ohlcv("2026-08-03", 30, close0=300.0)
    local = full_voo.iloc[:20]  # ends ~ late Aug
    storage.save_data("VOO", local)
    local_last = last_bar_date(local)
    new = full_voo.iloc[15:]  # overlaps last 5 bars + 10 new bars
    fetcher = MockFetcher(incremental=new)
    # With market_last=local_last → skip (old buggy REFERENCE path)
    assert (
        ensure_ticker_history(
            storage,
            fetcher,
            "VOO",
            pd.Timestamp("2026-12-07"),
            market_last=local_last,
        )
        == "skip"
    )
    # Without market_last → must incremental toward needed_end
    status = ensure_ticker_history(
        storage, fetcher, "VOO", pd.Timestamp("2026-12-07"), market_last=None
    )
    assert status == "incremental"
    assert last_bar_date(storage.load_data("VOO")) == last_bar_date(new)


def test_merge_ohlcv_dedupes_and_sorts():
    a = _ohlcv("2024-01-02", 3)
    b = _ohlcv("2024-01-03", 3, close0=50.0)
    out = merge_ohlcv(a, b)
    assert out.index.is_monotonic_increasing
    assert not out.index.duplicated().any()


def test_last_bday_weekend_snaps():
    sun = pd.Timestamp("2024-01-07")  # Sunday
    assert last_bday_on_or_before(sun) == pd.Timestamp("2024-01-05")


def test_ensure_universe_returns_existing_only(tmp_path):
    storage = StorageManager(data_dir=str(tmp_path / "data"))
    full = _ohlcv("2024-01-02", 8)
    fetcher = MockFetcher(full=full)
    # First ticker gets full; second full empty → missing
    class Selective(MockFetcher):
        def fetch_history(self, ticker, period="max", interval="1d", start=None, end=None):
            self.calls.append({"ticker": ticker})
            if ticker == "OK":
                return full.copy()
            return pd.DataFrame()

    f = Selective()
    got = ensure_universe(
        storage, f, ["OK", "BAD"], pd.Timestamp("2024-01-12"), progress_every=0
    )
    assert got == ["OK"]
