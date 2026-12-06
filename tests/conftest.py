"""
Shared pytest isolation: every test runs with cwd = its own ``tmp_path``.

``Backtester`` / ``MonteCarloRunner`` / ``src.main`` write cwd-relative ``logs/``
by default. Without this, harness runs overwrite production
``logs/simulation_state.json`` (shown by the dashboard) and append to
``logs/run_registry.csv``. Harness helpers (``tests.harness``) and policy
loaders resolve their inputs from absolute repo paths, so chdir is safe.

How to run
----------
Applied automatically by ``python -m pytest tests/ -q``.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
