"""
Harness: fixed-date backtest end-to-end on Mock data (v1.18.0) — no network.

- ``MonteCarloRunner.run_fixed`` runs the applied period exactly (last history date = applied end).
- ``simulation_state.json`` metadata records ``run_mode=fixed_date`` and requested/applied period.
- ``fixed_`` simulation id, ``run_manifest.json`` and ``logs/run_registry.csv`` are written.
- Random ``run()`` records ``run_mode=random``; direct ``Backtester`` stays ``unspecified``.

``monkeypatch.chdir(tmp_path)`` isolates ``logs/`` from production logs.

How to run
----------
From repo root::

    python -m pytest tests/test_fixed_date_smoke.py -q
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
import pytest

from src.engine.backtester import Backtester
from src.engine.monte_carlo import MonteCarloRunner
from src.logic.run_period import get_data_bounds, resolve_fixed_period
from tests.harness import mock_fx, mock_master_list, mock_storage


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    storage = mock_storage()
    voo = storage.load_data("VOO")
    return MonteCarloRunner(
        storage,
        mock_master_list(),
        benchmark_data=voo,
        export_charts=False,
    )


def _fx_kwargs():
    usd, jpy, hkd = mock_fx()
    return {"fx_usdkrw": usd, "fx_jpykrw": jpy, "fx_hkdkrw": hkd}


def _state(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "logs" / "simulation_state.json").read_text(encoding="utf-8"))


def test_run_fixed_uses_applied_period_and_records_meta(runner, tmp_path):
    bounds = get_data_bounds(runner.storage)
    period = resolve_fixed_period("2024-12-14", n_days=10, bounds=bounds)  # Saturday
    assert period.start == pd.Timestamp("2024-12-16")

    bt = runner.run_fixed(
        period,
        output_file="logs/simulation_report_fixed.csv",
        backtester_kwargs=_fx_kwargs(),
    )

    assert pd.Timestamp(bt.history[0]["date"]) == period.start
    assert pd.Timestamp(bt.history[-1]["date"]) == period.end
    assert bt.simulation_id.startswith("fixed_")

    meta = _state(tmp_path)["metadata"]
    assert meta["run_mode"] == "fixed_date"
    assert meta["run_period"]["requested_start"] == "2024-12-14"
    assert meta["run_period"]["applied_start"] == "2024-12-16"
    assert meta["run_period"]["applied_end"] == period.end.strftime("%Y-%m-%d")
    assert bt.history[-1]["run_mode"] == "fixed_date"
    assert bt.history[-1]["run_applied_start"] == "2024-12-16"

    manifest = tmp_path / "logs" / "snapshots" / bt.simulation_id / "run_1" / "run_manifest.json"
    assert manifest.exists()
    assert json.loads(manifest.read_text(encoding="utf-8"))["run_mode"] == "fixed_date"

    registry = pd.read_csv(tmp_path / "logs" / "run_registry.csv")
    assert list(registry["run_mode"]) == ["fixed_date"]
    assert registry["applied_start"].iloc[0] == "2024-12-16"

    report = pd.read_csv(tmp_path / "logs" / "simulation_report_fixed.csv")
    assert report["run_mode"].iloc[0] == "fixed_date"


def test_random_run_records_random_mode(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(random, "choice", lambda seq: pd.Timestamp("2024-12-16"))
    runner.run(
        n_simulations=1,
        days_per_sim=5,
        calendar_end=pd.Timestamp("2024-12-31"),
        backtester_kwargs=_fx_kwargs(),
    )
    meta = _state(tmp_path)["metadata"]
    assert meta["run_mode"] == "random"
    registry = pd.read_csv(tmp_path / "logs" / "run_registry.csv")
    assert list(registry["run_mode"]) == ["random"]


def test_direct_backtester_is_unspecified(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bt = Backtester(
        pd.Timestamp("2024-12-23"),
        pd.Timestamp("2024-12-27"),
        storage=mock_storage(),
        **_fx_kwargs(),
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(mock_master_list())
    bt.run()
    assert _state(tmp_path)["metadata"]["run_mode"] == "unspecified"
