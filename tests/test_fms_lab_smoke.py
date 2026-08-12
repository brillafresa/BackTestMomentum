"""FMS lab session budgets + panel smoke on fixtures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.logic.fms_lab.fx_integrity import usd_fx_stuck_at_one
from src.logic.fms_lab.metrics import beats_baseline
from src.logic.fms_lab.panels import (
    attach_labels,
    build_asof_feature_rows,
    forward_labels,
    weekly_asofs,
)
from src.logic.fms_lab.session import BudgetExceeded, LabSession, MARGINS
from tests.harness import mock_fx, mock_storage


def test_lab_session_trial_budget(tmp_path, monkeypatch) -> None:
    import src.logic.fms_lab.session as sess_mod

    monkeypatch.setattr(sess_mod, "LAB_DIR", tmp_path)
    s = LabSession(session_id="t1")
    s.save()
    for i in range(3):
        s.record_trial(val_improved=False)
    assert s.trial_count == 3


def test_lab_session_early_stop(tmp_path, monkeypatch) -> None:
    import src.logic.fms_lab.session as sess_mod

    monkeypatch.setattr(sess_mod, "LAB_DIR", tmp_path)
    monkeypatch.setitem(sess_mod.BUDGETS, "early_stop_no_improve", 3)
    monkeypatch.setitem(sess_mod.BUDGETS, "max_ranking_trials", 150)
    s = LabSession(session_id="t2")
    s.record_trial(val_improved=False)
    s.record_trial(val_improved=False)
    with pytest.raises(BudgetExceeded):
        s.record_trial(val_improved=False)


def test_forward_labels_and_weekly_asofs() -> None:
    idx = pd.bdate_range("2020-01-01", periods=100)
    close = pd.Series(range(100, 200), index=idx, dtype=float)
    labs = forward_labels(close, idx[10])
    assert labs["y_5"] is not None
    asofs = weekly_asofs("2020-01-01", "2020-03-01")
    assert len(asofs) >= 4


def test_fx_stuck_detection() -> None:
    idx = pd.bdate_range("2016-01-01", periods=20)
    s = pd.Series(1.0, index=idx)
    spans = usd_fx_stuck_at_one(s, min_days=5)
    assert spans


def test_panel_smoke_fixtures() -> None:
    storage = mock_storage()
    usd, jpy, hkd = mock_fx()
    tickers = ["VOO", "QQQ", "MOCKA", "005930.KS"]
    data_map = {}
    for t in tickers:
        df = storage.load_data(t)
        if df is not None:
            df = df.copy()
            df.index = pd.to_datetime(df.index)
            data_map[t] = df
    assert data_map
    asof = max(df.index.max() for df in data_map.values()) - pd.Timedelta(days=30)
    asof = pd.Timestamp(asof)
    fms_df = build_asof_feature_rows(
        data_map, asof, fx_usdkrw=usd, fx_jpykrw=jpy, fx_hkdkrw=hkd
    )
    assert not fms_df.empty
    labeled = attach_labels(fms_df, data_map, asof)
    assert "y_20" in labeled.columns


def test_beats_baseline_margins() -> None:
    base = {
        "mean_rank_ic_20": 0.02,
        "mean_top20_excess_20": 0.01,
        "mean_top20_hit_m7_30d": 0.40,
    }
    good = {
        "mean_rank_ic_20": 0.04,
        "mean_top20_excess_20": 0.01,
        "mean_top20_hit_m7_30d": 0.40,
    }
    assert beats_baseline(
        good,
        base,
        min_ic_delta=MARGINS["min_rank_ic_20_delta"],
        min_excess_delta=MARGINS["min_top20_excess_20_delta"],
        max_hit_worsen=MARGINS["max_hit_m7_worsen"],
    )
