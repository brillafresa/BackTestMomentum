"""
Harness for Momentum v5.0.0 alive_pullback FMS (absolute nonlinear scorer).

Locks frozen params, synthetic golden score, fixture-panel ranks, and
reference-invariance. No DataFetcher / network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.logic.analysis import FMSCalculator
from src.logic.fms_features import (
    PRODUCTION_ALIVE_PULLBACK_PARAMS,
    PRODUCTION_FORMULA_ID,
    build_panel_feature_frame,
    score_alive_pullback_from_params,
    score_legacy_sparse_fms_features,
    score_production_fms_features,
)
from tests.harness import mock_fx, mock_master_list, mock_storage

# Golden from Momentum core on the same synthetic feature row (2026-08-09).
SYN_ALIVE_PULLBACK_FMS = 1.1639300692598085

# Golden ranks from Momentum score_production_fms_features on harness KRW panel
# (fixtures as of setup_mock_universe, all non-TQQQ tickers, FX-scaled US).
FIXTURE_TOP3 = ("MOCKC", "QQQ", "MOCKD")
FIXTURE_FMS = {
    "MOCKC": 1.636071,
    "QQQ": 1.498966,
    "MOCKD": 1.473792,
    "102110.KS": 1.470513,
    "005930.KS": 1.379690,
    "000660.KS": 1.353461,
    "MOCKB": 1.199915,
    "MOCKA": 0.877447,
    "IAU": 0.808186,
    "VOO": 0.603779,
    "035420.KQ": 0.537413,
}


def test_production_formula_id() -> None:
    assert PRODUCTION_FORMULA_ID == "alive_pullback_v5"


def test_frozen_alive_pullback_params_lock() -> None:
    assert PRODUCTION_ALIVE_PULLBACK_PARAMS["floor"] == pytest.approx(
        0.012329795708609646
    )
    assert PRODUCTION_ALIVE_PULLBACK_PARAMS["w_recent"] == pytest.approx(
        1.081707572804269
    )
    assert PRODUCTION_ALIVE_PULLBACK_PARAMS["alive_boost"] == pytest.approx(
        3.130448039775118
    )


def test_alive_pullback_synthetic_golden() -> None:
    feat = pd.DataFrame(
        {
            "SEG_RET_0_5": [0.02],
            "SEG_RET_5_21": [-0.01],
            "SEG_RET_21_63": [0.08],
            "PRIOR_SUPPORT_SIGN": [1.0],
            "R_3M": [0.10],
            "R2_3M": [0.85],
            "RECENT_UP_DAYS_5D": [4.0],
            "MID_DIP_RECOVERY": [0.0002],
            "STALE_AFTER_RUN": [0.0],
            "RECENT_JUMP_SHARE_5D": [0.25],
            "TREND_EFFICIENCY_REWARD_15D": [0.4],
        },
        index=["SYN"],
    )
    score = score_alive_pullback_from_params(feat, PRODUCTION_ALIVE_PULLBACK_PARAMS)
    assert float(score.iloc[0]) == pytest.approx(SYN_ALIVE_PULLBACK_FMS, rel=1e-9)


def test_disqualified_symbols_is_noop_for_production() -> None:
    """Momentum v5.1.0: disqualified_symbols does not overwrite pure FMS."""
    idx = pd.date_range("2024-01-01", periods=80, freq="B")
    prices = pd.DataFrame(
        {
            "OK": 100.0 * np.exp(np.cumsum(np.full(80, 0.003))),
            "BAD": 100.0 * np.exp(np.cumsum(np.full(80, 0.003))),
        },
        index=idx,
    )
    feats = build_panel_feature_frame(prices)
    plain = score_production_fms_features(feats)
    with_dq = score_production_fms_features(feats, disqualified_symbols={"BAD"})
    assert float(with_dq.loc["BAD"]) == pytest.approx(float(plain.loc["BAD"]))
    assert float(with_dq.loc["OK"]) == pytest.approx(float(plain.loc["OK"]))
    assert float(with_dq.loc["BAD"]) != pytest.approx(-999.0)


def test_legacy_sparse_still_applies_minus_999() -> None:
    """Archive sparse scorer retains -999 overwrite (not production path)."""
    idx = pd.date_range("2024-01-01", periods=80, freq="B")
    prices = pd.DataFrame(
        {
            "OK": 100.0 * np.exp(np.cumsum(np.full(80, 0.003))),
            "BAD": 100.0 * np.exp(np.cumsum(np.full(80, 0.003))),
        },
        index=idx,
    )
    feats = build_panel_feature_frame(prices)
    scores = score_legacy_sparse_fms_features(feats, disqualified_symbols={"BAD"})
    assert float(scores.loc["BAD"]) == pytest.approx(-999.0)
    assert float(scores.loc["OK"]) != pytest.approx(-999.0)


def _fixture_krw_panel() -> pd.DataFrame:
    storage = mock_storage()
    usdkrw, _, hkdkrw = mock_fx()
    cols = {}
    for t in mock_master_list():
        if t == "TQQQ":
            continue
        df = storage.load_data(t)
        if df is None or df.empty:
            continue
        s = FMSCalculator._krw_price_series_for_fms(
            t, df, usdkrw, None, fx_hkdkrw=hkdkrw
        )
        if not s.empty:
            cols[t] = s
    panel = pd.DataFrame(cols)
    return panel.ffill().dropna(how="any")


def test_fixture_panel_fms_matches_momentum_golden() -> None:
    panel = _fixture_krw_panel()
    feats = build_panel_feature_frame(panel)
    scores = score_production_fms_features(feats).sort_values(ascending=False)
    for ticker, expected in FIXTURE_FMS.items():
        assert float(scores.loc[ticker]) == pytest.approx(expected, rel=1e-5, abs=1e-5)
    # Rank order among the original US/KR golden set (HK may interleave overall).
    ranked_known = scores.loc[list(FIXTURE_FMS.keys())].sort_values(ascending=False)
    assert tuple(ranked_known.index[:3]) == FIXTURE_TOP3


def test_calculate_fms_matches_alive_pullback_and_ignores_reference() -> None:
    """Public API must score v5 absolute FMS; reference_tickers unused for score."""
    storage = mock_storage()
    usdkrw, jpykrw, hkdkrw = mock_fx()
    data_map = {}
    for t in mock_master_list():
        if t == "TQQQ":
            continue
        df = storage.load_data(t)
        if df is not None and len(df) >= 63:
            data_map[t] = df

    base = FMSCalculator.calculate_fms(
        data_map,
        fx_usdkrw=usdkrw,
        fx_jpykrw=jpykrw,
        fx_hkdkrw=hkdkrw,
        reference_tickers=set(),
    )
    with_ref = FMSCalculator.calculate_fms(
        data_map,
        fx_usdkrw=usdkrw,
        fx_jpykrw=jpykrw,
        fx_hkdkrw=hkdkrw,
        reference_tickers={"MOCKA", "MOCKB"},
    )
    assert not base.empty
    assert "FMS" in base.columns
    pd.testing.assert_series_equal(
        base["FMS"].sort_index(),
        with_ref["FMS"].sort_index(),
        check_names=False,
    )
    ranked_known = base["FMS"].loc[list(FIXTURE_FMS.keys())].sort_values(ascending=False)
    assert ranked_known.index[0] == "MOCKC"
    assert float(ranked_known.loc["MOCKC"]) == pytest.approx(
        FIXTURE_FMS["MOCKC"], rel=1e-4, abs=1e-4
    )
