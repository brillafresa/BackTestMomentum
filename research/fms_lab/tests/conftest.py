"""Isolation guard for research/fms_lab unit tests (cwd=tmp_path, no network)."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_cwd_and_block_fetcher(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    try:
        from src.data.fetcher import DataFetcher

        def _forbidden_fetch(*args, **kwargs):
            raise AssertionError("Network fetch (DataFetcher) forbidden in research harness tests")

        monkeypatch.setattr(DataFetcher, "fetch_history", _forbidden_fetch)
    except ImportError:
        pass
