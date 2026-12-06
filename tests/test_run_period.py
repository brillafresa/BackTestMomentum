"""
Harness: fixed-date run period resolution (v1.18.0) — pure logic, no network.

- Weekend-only snap (calendar="weekday"): start -> next Monday, end -> previous Friday.
  Weekday holidays are NOT snapped (fills defer per ticker, as before).
- Duration matches random mode: end = start + N business days (252 -> 253 decision days).
- Validation errors raise ``RunPeriodError`` with a stable ``code`` (no crash).

How to run
----------
From repo root::

    python -m pytest tests/test_run_period.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.storage import StorageManager
from src.logic.run_period import (
    CALENDAR_WEEKDAY,
    RUN_MODE_FIXED,
    DataBounds,
    RunPeriodError,
    get_data_bounds,
    resolve_fixed_period,
    snap_end_backward,
    snap_start_forward,
)
from src.logic.sim_bounds import MIN_BACKTEST_START

BOUNDS = DataBounds(
    first=pd.Timestamp("2015-01-02"),
    last=pd.Timestamp("2026-08-25"),
    tickers=("VOO", "102110.KS"),
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2021-03-06", "2021-03-08"),  # Saturday -> Monday
        ("2021-03-07", "2021-03-08"),  # Sunday -> Monday
        ("2021-03-04", "2021-03-04"),  # Thursday unchanged
        ("2021-07-05", "2021-07-05"),  # US holiday (weekday) is not snapped
    ],
)
def test_snap_start_forward(raw, expected):
    assert snap_start_forward(raw) == pd.Timestamp(expected)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2021-03-06", "2021-03-05"),  # Saturday -> Friday
        ("2021-03-07", "2021-03-05"),  # Sunday -> Friday
        ("2021-07-05", "2021-07-05"),
    ],
)
def test_snap_end_backward(raw, expected):
    assert snap_end_backward(raw) == pd.Timestamp(expected)


def test_days_mode_matches_random_mode_semantics():
    period = resolve_fixed_period("2021-03-04", n_days=252, bounds=BOUNDS)
    expected_end = pd.bdate_range("2021-03-04", periods=253)[-1]
    assert period.start == pd.Timestamp("2021-03-04")
    assert period.end == expected_end
    assert period.elapsed_days == 252
    assert period.decision_days == 253
    assert period.end_basis == "days"
    assert period.start_snapped is False and period.end_snapped is False
    assert period.calendar == CALENDAR_WEEKDAY
    assert period.mode == RUN_MODE_FIXED


def test_weekend_start_is_snapped_with_reason():
    period = resolve_fixed_period("2021-03-06", n_days=10, bounds=BOUNDS)
    assert period.start == pd.Timestamp("2021-03-08")
    assert period.start_snapped is True
    assert "토요일" in period.snap_reason
    assert period.requested_start == pd.Timestamp("2021-03-06")


def test_end_date_mode_snaps_weekend_end_and_counts_inclusive_days():
    period = resolve_fixed_period("2021-03-04", end="2021-03-14", bounds=BOUNDS)
    assert period.end == pd.Timestamp("2021-03-12")
    assert period.end_snapped is True
    assert period.end_basis == "end_date"
    # Mar 4, 5, 8, 9, 10, 11, 12
    assert period.decision_days == 7
    assert period.elapsed_days == 6


def test_to_meta_records_requested_and_applied_values():
    meta = resolve_fixed_period("2021-03-06", n_days=10, bounds=BOUNDS).to_meta()
    assert meta["run_mode"] == RUN_MODE_FIXED
    assert meta["requested_start"] == "2021-03-06"
    assert meta["applied_start"] == "2021-03-08"
    assert meta["requested_days"] == 10
    assert meta["requested_end"] is None
    assert meta["decision_days"] == 11
    assert meta["calendar"] == CALENDAR_WEEKDAY


@pytest.mark.parametrize(
    "kwargs, code",
    [
        (dict(start="2015-01-02", n_days=10), "before_min_start"),
        (dict(start="2026-09-01", n_days=5), "start_after_data"),
        (dict(start="2026-06-01", n_days=252), "end_after_data"),
        (dict(start="2021-03-04", end="2021-03-01"), "end_before_start"),
        (dict(start="2021-03-04", end="2021-03-05"), "too_short"),
        (dict(start="2021-03-04", end="2021-06-01", n_days=10), "end_and_days"),
        (dict(start="2021-03-04"), "missing_end"),
        (dict(start="2021-03-04", n_days=0), "days_non_positive"),
        (dict(start=None, n_days=10), "missing_start"),
    ],
)
def test_validation_errors_have_codes(kwargs, code):
    start = kwargs.pop("start")
    with pytest.raises(RunPeriodError) as exc:
        resolve_fixed_period(start, bounds=BOUNDS, **kwargs)
    assert exc.value.code == code
    assert str(exc.value)


def test_insufficient_warmup_after_data_start():
    late = DataBounds(
        first=pd.Timestamp("2021-01-04"),
        last=pd.Timestamp("2026-08-25"),
        tickers=("VOO",),
    )
    with pytest.raises(RunPeriodError) as exc:
        resolve_fixed_period("2021-03-04", n_days=10, bounds=late)
    assert exc.value.code == "insufficient_warmup"


def test_missing_reference_data_is_an_error_not_a_crash():
    with pytest.raises(RunPeriodError) as exc:
        resolve_fixed_period("2021-03-04", n_days=10, bounds=None)
    assert exc.value.code == "no_data"
    assert "데이터" in str(exc.value)


def test_min_backtest_start_itself_is_allowed():
    period = resolve_fixed_period(MIN_BACKTEST_START, n_days=10, bounds=BOUNDS)
    assert period.start == MIN_BACKTEST_START


def _write_parquet(storage: StorageManager, ticker: str, start: str, periods: int) -> None:
    idx = pd.bdate_range(start, periods=periods)
    closes = np.linspace(100.0, 110.0, periods)
    df = pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1_000},
        index=idx,
    )
    storage.save_data(ticker, df)


def test_get_data_bounds_is_conservative(tmp_path):
    storage = StorageManager(data_dir=str(tmp_path))
    _write_parquet(storage, "VOO", "2016-01-04", 500)
    _write_parquet(storage, "102110.KS", "2016-03-01", 400)
    bounds = get_data_bounds(storage)
    voo = storage.load_data("VOO")
    ks = storage.load_data("102110.KS")
    assert bounds.first == max(voo.index.min(), ks.index.min())
    assert bounds.last == min(voo.index.max(), ks.index.max())
    assert set(bounds.tickers) == {"VOO", "102110.KS"}


def test_get_data_bounds_uses_available_refs_and_none_when_empty(tmp_path):
    storage = StorageManager(data_dir=str(tmp_path))
    assert get_data_bounds(storage) is None
    _write_parquet(storage, "VOO", "2016-01-04", 300)
    bounds = get_data_bounds(storage)
    assert bounds.tickers == ("VOO",)
