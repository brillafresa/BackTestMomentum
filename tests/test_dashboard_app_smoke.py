"""
Harness: full dashboard ``src/dashboard/app.py`` renders (v1.18.0) — AppTest, no network.

- A copy of ``app.py`` runs under ``tmp_path/src/dashboard/`` so its repo-root-relative
  ``logs/simulation_state.json`` resolves to ``tmp_path/logs`` (never production logs).
- The state file comes from a mock fixed-date run (``MonteCarloRunner.run_fixed``).
- ``st.rerun`` (end of the auto-refresh loop, after a 1 s sleep) becomes ``st.stop`` and
  ``yfinance.download`` (VIX) returns empty, so the script renders once without network.
  Do not patch ``time.sleep``: AppTest's own wait loop uses it.
- Checks: imports resolve, sidebar run controls exist, main area shows run mode and
  applied period.

How to run
----------
From repo root::

    python -m pytest tests/test_dashboard_app_smoke.py -q
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit.testing.v1 import AppTest

from src.dashboard.run_controls import MODE_RANDOM_LABEL
from src.engine.monte_carlo import MonteCarloRunner
from src.logic.run_period import get_data_bounds, resolve_fixed_period
from tests.harness import ROOT, mock_fx, mock_master_list, mock_storage


def _write_mock_state() -> None:
    storage = mock_storage()
    usd, jpy, hkd = mock_fx()
    runner = MonteCarloRunner(
        storage, mock_master_list(), benchmark_data=storage.load_data("VOO"), export_charts=False
    )
    period = resolve_fixed_period("2024-12-16", n_days=5, bounds=get_data_bounds(storage))
    runner.run_fixed(period, backtester_kwargs={"fx_usdkrw": usd, "fx_jpykrw": jpy, "fx_hkdkrw": hkd})


def test_app_renders_run_controls_and_run_mode(tmp_path, monkeypatch):
    app_dir = tmp_path / "src" / "dashboard"
    app_dir.mkdir(parents=True)
    shutil.copy(ROOT / "src" / "dashboard" / "app.py", app_dir / "app.py")
    _write_mock_state()
    assert (tmp_path / "logs" / "simulation_state.json").exists()

    monkeypatch.setattr(st, "rerun", st.stop)
    monkeypatch.setattr(yf, "download", lambda *a, **k: pd.DataFrame())

    at = AppTest.from_file(str(Path(app_dir / "app.py")), default_timeout=120)
    at.run()

    assert not at.exception, at.exception
    assert at.radio(key="run_mode").value == MODE_RANDOM_LABEL
    assert at.button(key="run_start").disabled is False
    captions = [c.value for c in at.caption]
    assert any("지정 날짜" in c and "2024-12-16" in c for c in captions), captions
    assert any("프로덕션 기본(N2)" in c for c in captions), captions
    assert any("전략 설정" in c and "daily_close_next_open" in c for c in captions), captions
