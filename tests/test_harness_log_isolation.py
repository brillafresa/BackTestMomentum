"""
Harness: production ``logs/`` is never written by isolation runs (v1.18.0).

- ``Backtester(log_dir=...)`` writes state / snapshots only under the injected dir.
- With the shared ``conftest`` chdir, the default ``logs/`` resolves under
  ``tmp_path``, never the repository ``logs/`` the dashboard reads.

How to run
----------
From repo root::

    python -m pytest tests/test_harness_log_isolation.py -q
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from src.engine.backtester import Backtester
from tests.harness import ROOT, mock_fx, mock_master_list, mock_storage


def _fx_kwargs():
    usd, jpy, hkd = mock_fx()
    return {"fx_usdkrw": usd, "fx_jpykrw": jpy, "fx_hkdkrw": hkd}


def test_injected_log_dir_receives_state(tmp_path):
    target = tmp_path / "harness_logs"
    bt = Backtester(
        pd.Timestamp("2024-12-23"),
        pd.Timestamp("2024-12-27"),
        storage=mock_storage(),
        log_dir=str(target),
        **_fx_kwargs(),
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(mock_master_list())
    bt.run()
    assert (target / "simulation_state.json").exists()
    assert not (tmp_path / "logs" / "simulation_state.json").exists()


def test_default_log_dir_is_isolated_from_repo(tmp_path):
    repo_state = ROOT / "logs" / "simulation_state.json"
    before = repo_state.stat().st_mtime if repo_state.exists() else None
    assert Path(os.getcwd()).resolve() == tmp_path.resolve()

    bt = Backtester(
        pd.Timestamp("2024-12-23"),
        pd.Timestamp("2024-12-27"),
        storage=mock_storage(),
        **_fx_kwargs(),
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(mock_master_list())
    bt.run()

    assert (tmp_path / "logs" / "simulation_state.json").exists()
    after = repo_state.stat().st_mtime if repo_state.exists() else None
    assert before == after
