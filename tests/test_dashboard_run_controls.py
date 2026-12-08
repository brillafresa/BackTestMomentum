"""
Harness: dashboard run controls (v1.18.0) — Streamlit AppTest, tmp parquet, no network.

- Default mode is random; start button enabled (same command as before: ``--full``).
- Fixed-date mode previews the applied start / end / total decision days.
- Out-of-range input shows ``st.error`` and disables the start button.
- Command building and PID helpers are pure / Streamlit-free.

How to run
----------
From repo root::

    python -m pytest tests/test_dashboard_run_controls.py -q
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.dashboard.run_config import build_run_command
from src.dashboard.run_controls import (
    MODE_FIXED_LABEL,
    MODE_RANDOM_LABEL,
    evaluate_run_inputs,
)
from src.data.storage import StorageManager
from src.engine.run_process import is_running, read_pid
from src.logic.run_period import DataBounds

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = DataBounds(pd.Timestamp("2016-01-04"), pd.Timestamp("2022-12-30"), ("VOO", "102110.KS"))


def test_build_command_random_matches_previous_full_run():
    assert build_run_command("py", "random") == ["py", "-m", "src.main", "--full"]


def test_build_command_fixed_days_with_no_fetch():
    cmd = build_run_command("py", "fixed", start_date="2021-03-04", days=252, no_fetch=True)
    assert cmd == ["py", "-m", "src.main", "--start-date", "2021-03-04", "--days", "252", "--no-fetch"]


def test_build_command_fixed_end_date():
    cmd = build_run_command("py", "fixed", start_date="2021-03-04", end_date="2022-01-03", no_fetch=False)
    assert cmd == ["py", "-m", "src.main", "--start-date", "2021-03-04", "--end-date", "2022-01-03"]


def test_evaluate_inputs_random_is_always_ok():
    ev = evaluate_run_inputs("random", bounds=None)
    assert ev.ok and ev.period is None


def test_evaluate_inputs_fixed_out_of_range():
    ev = evaluate_run_inputs(
        "fixed", start=dt.date(2021, 3, 4), end_basis="days", days=5000, bounds=BOUNDS
    )
    assert not ev.ok
    assert ev.error_code == "end_after_data"


def test_evaluate_inputs_fixed_ok():
    ev = evaluate_run_inputs(
        "fixed", start=dt.date(2021, 3, 6), end_basis="days", days=252, bounds=BOUNDS
    )
    assert ev.ok
    assert ev.period.start == pd.Timestamp("2021-03-08")
    assert ev.period.decision_days == 253


def test_pid_helpers(tmp_path):
    pid_file = tmp_path / "sim.pid"
    assert read_pid(str(pid_file)) is None
    pid_file.write_text("not-a-pid", encoding="utf-8")
    assert read_pid(str(pid_file)) is None
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    assert read_pid(str(pid_file)) == os.getpid()
    assert is_running(os.getpid()) is True
    assert is_running(2_000_000_000) is False


def _write_refs(data_dir: Path) -> None:
    storage = StorageManager(data_dir=str(data_dir))
    idx = pd.bdate_range("2016-01-04", "2022-12-30")
    closes = np.linspace(100.0, 200.0, len(idx))
    df = pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1_000},
        index=idx,
    )
    storage.save_data("VOO", df)
    storage.save_data("102110.KS", df)


def _controls_app(root: str, data_dir: str, pid_file: str) -> None:
    import sys

    if root not in sys.path:
        sys.path.insert(0, root)
    from src.dashboard.run_controls import render_run_controls

    render_run_controls(root=root, data_dir=data_dir, pid_file=pid_file)


@pytest.fixture
def app(tmp_path):
    data_dir = tmp_path / "data"
    _write_refs(data_dir)
    at = AppTest.from_function(
        _controls_app,
        args=(str(ROOT), str(data_dir), str(tmp_path / "sim.pid")),
        default_timeout=60,
    )
    at.run()
    assert not at.exception
    return at


def test_default_is_random_and_start_enabled(app):
    assert app.radio(key="run_mode").value == MODE_RANDOM_LABEL
    assert app.button(key="run_start").disabled is False


def test_fixed_mode_previews_applied_period(app):
    app.radio(key="run_mode").set_value(MODE_FIXED_LABEL).run()
    assert not app.exception
    previews = [s.value for s in app.success]
    assert any("적용:" in p and "2021-03-04" in p and "253" in p for p in previews), previews
    assert app.button(key="run_start").disabled is False


def test_fixed_mode_has_no_cache_checkbox_and_command_fetches(app):
    """Dashboard always incremental-fetches; --no-fetch UI removed."""
    app.radio(key="run_mode").set_value(MODE_FIXED_LABEL).run()
    assert not app.exception
    keys = [c.key for c in app.checkbox]
    assert "run_no_fetch" not in keys
    cmd = build_run_command(
        "py", "fixed", start_date="2021-03-04", days=252
    )
    assert "--no-fetch" not in cmd


def test_fixed_date_widgets_max_is_today(app):
    """Start/end pickers allow through today, not stale cache last (fixture ends 2022)."""
    today = dt.date.today()
    app.radio(key="run_mode").set_value(MODE_FIXED_LABEL).run()
    assert not app.exception
    start_w = app.date_input(key="run_start_date")
    assert start_w.max == today
    # Switch to end-date basis — default end is today, max is today.
    from src.dashboard.run_controls import END_BASIS_DATE_LABEL

    app.radio(key="run_end_basis").set_value(END_BASIS_DATE_LABEL).run()
    assert not app.exception
    end_w = app.date_input(key="run_end_date")
    assert end_w.max == today
    assert end_w.value == today
    # Selecting today (beyond fixture cache 2022-12-30) must not block start.
    assert app.button(key="run_start").disabled is False
    assert app.success, "expected period preview for end=today"


def test_out_of_range_shows_error_and_disables_start(app):
    app.radio(key="run_mode").set_value(MODE_FIXED_LABEL).run()
    app.number_input(key="run_days").set_value(5000).run()
    assert not app.exception
    assert app.error, "expected st.error for out-of-range period"
    assert "데이터" in app.error[0].value
    assert app.button(key="run_start").disabled is True
