"""
Harness: end-of-run chart snapshot export (growth + portfolio).

Purpose
-------
Lock ``src.engine.chart_export.export_run_charts``:

- Builds figures from Mock history (no network / no DataFetcher)
- Writes HTML under ``logs/chart_snapshots/...`` (PNG optional via kaleido)
- Empty history → no crash / empty result

How to run
----------
From repo root::

    python -m pytest tests/test_chart_export.py -q
"""

from __future__ import annotations

import os
from pathlib import Path

from src.engine.chart_export import (
    build_growth_figure,
    build_portfolio_figure,
    export_run_charts,
)


def _mock_history():
    return [
        {
            "date": "2024-01-02",
            "cash": 200_000_000.0,
            "equity": 300_000_000.0,
            "positions": 1,
            "holdings": [
                {
                    "ticker": "AAA.KS",
                    "shares": 10,
                    "invested": 100_000_000.0,
                }
            ],
            "benchmark_price": 100.0,
        },
        {
            "date": "2024-01-03",
            "cash": 180_000_000.0,
            "equity": 310_000_000.0,
            "positions": 1,
            "holdings": [
                {
                    "ticker": "AAA.KS",
                    "shares": 10,
                    "invested": 130_000_000.0,
                }
            ],
            "benchmark_price": 101.0,
        },
    ]


def test_build_figures_from_mock_history():
    hist = _mock_history()
    meta = {
        "initial_capital": 300_000_000,
        "start_date": "2024-01-02",
        "end_date": "2024-01-03",
        "simulation_id": "harness_charts",
        "run_id": 1,
    }
    assert build_growth_figure(hist, meta) is not None
    assert build_portfolio_figure(hist, meta) is not None


def test_export_run_charts_writes_html(tmp_path: Path):
    hist = _mock_history()
    meta = {
        "initial_capital": 300_000_000,
        "start_date": "2024-01-02",
        "end_date": "2024-01-03",
        "simulation_id": "harness_charts",
        "run_id": 7,
    }
    written = export_run_charts(hist, meta, log_dir=str(tmp_path))
    assert written.get("growth_html")
    assert written.get("portfolio_html")
    assert os.path.isfile(written["growth_html"])
    assert os.path.isfile(written["portfolio_html"])
    out = tmp_path / "chart_snapshots" / "harness_charts" / "run_7"
    assert out.is_dir()


def test_export_empty_history_noop(tmp_path: Path):
    assert export_run_charts([], {"simulation_id": "x", "run_id": 1}, log_dir=str(tmp_path)) == {}
