"""
Harness: Step 3B opt-in FMS formulas (v1.21.0) — no network.

- Default ``calculate_fms`` output is bit-identical to the frozen v1.20.0 golden frames.
- ``step25_*`` ids dispatch to M4 / S1 / Q4 with ``FMS = k * FMS_RAW`` (k fixed from 2018-2022).
- Tradeable / Filter_Status are identical to the production frame (no FMS overwrite).
- M4 hand-computed from raw KRW prices matches ``FMS_RAW``.
- 0-baseline and 4M/6M -> 3M fallbacks.
- No lookahead: bars and FX after the as-of date never change the score.

How to run
----------
From repo root::

    python -m pytest tests/test_step25_formula_option.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.logic.analysis import FMSCalculator
from src.logic.fms_features import PRODUCTION_FORMULA_ID
from src.logic.fms_lab.formulas_step25 import (
    STEP25_FORMULA_IDS,
    STEP25_M4,
    STEP25_Q4,
    STEP25_S1,
    STEP25_SCALE_K,
    is_step25_formula,
    score_step25_raw,
)
from tests.harness import FIXTURES, mock_fx, mock_master_list, mock_storage
from tests.harness.step3b_world import build_trend_world

GOLDEN_DATES = ("2024-06-28", "2024-10-15", "2024-12-31")


def _mock_map(asof: str):
    ts = pd.Timestamp(asof)
    st = mock_storage()
    out = {}
    for s in mock_master_list():
        df = st.load_data(s)
        if df is not None:
            out[s] = df[df.index <= ts]
    return out


def _fx_kw():
    usd, jpy, hkd = mock_fx()
    return {"fx_usdkrw": usd, "fx_jpykrw": jpy, "fx_hkdkrw": hkd}


def test_scale_constants_are_frozen():
    assert STEP25_FORMULA_IDS == (STEP25_M4, STEP25_S1, STEP25_Q4)
    assert STEP25_SCALE_K == {
        "step25_m4_r3m_r4m_bridge": 6.234,
        "step25_s1_invariant_core": 4.847,
        "step25_q4_mid_support": 6.039,
    }
    assert all(is_step25_formula(f) for f in STEP25_FORMULA_IDS)
    assert not is_step25_formula(PRODUCTION_FORMULA_ID)
    assert not is_step25_formula(None)


@pytest.mark.parametrize("asof", GOLDEN_DATES)
def test_default_production_frame_is_bit_identical_to_v120_golden(asof):
    golden = pd.read_parquet(FIXTURES / "golden" / f"fms_prod_v120_{asof}.parquet")
    got = FMSCalculator.calculate_fms(_mock_map(asof), **_fx_kw())
    explicit = FMSCalculator.calculate_fms(
        _mock_map(asof), formula_id=PRODUCTION_FORMULA_ID, **_fx_kw()
    )
    pd.testing.assert_frame_equal(got, golden, check_exact=True)
    pd.testing.assert_frame_equal(explicit, golden, check_exact=True)
    assert "FMS_RAW" not in got.columns


@pytest.mark.parametrize("fid", STEP25_FORMULA_IDS)
def test_step25_dispatch_scaling_and_tradeable_parity(fid):
    dm = _mock_map("2024-12-31")
    prod = FMSCalculator.calculate_fms(dm, **_fx_kw())
    got = FMSCalculator.calculate_fms(dm, formula_id=fid, **_fx_kw())
    assert set(got.index) == set(prod.index)
    raw = got["FMS_RAW"].to_numpy(dtype=float)
    assert np.isfinite(raw).all()
    assert np.array_equal(got["FMS"].to_numpy(dtype=float), STEP25_SCALE_K[fid] * raw)
    assert list(got.index) == list(got.sort_values("FMS", ascending=False).index)
    p = prod.reindex(got.index)
    assert got["Tradeable"].tolist() == p["Tradeable"].tolist()
    assert got["Filter_Status"].tolist() == p["Filter_Status"].tolist()
    # Different scorer => different ordering/values than production on at least one name
    assert not np.allclose(got["FMS"].to_numpy(), p["FMS"].to_numpy())


def _r2_window(s: np.ndarray, w: int) -> float:
    recent = s[-w:]
    y = np.log(recent / recent[0])
    x = np.arange(w, dtype=float)
    r = np.corrcoef(x, y)[0, 1]
    return float(r * r)


def test_m4_matches_hand_computation_from_raw_prices(tmp_path):
    storage, syms, (usd, jpy, hkd) = build_trend_world(tmp_path / "world")
    asof = pd.Timestamp("2024-06-28")
    dm = {s: storage.load_data(s)[lambda d: d.index <= asof] for s in syms}
    got = FMSCalculator.calculate_fms(
        dm, fx_usdkrw=usd, fx_jpykrw=jpy, fx_hkdkrw=hkd, formula_id=STEP25_M4
    )
    # KR listing: KRW-native, no FX. World has no gaps on non-holiday B-days.
    sym = "005930.KS"
    s = dm[sym]["Adj Close"]
    s = s.reindex(pd.bdate_range(s.index[0], s.index[-1])).ffill().to_numpy(dtype=float)
    r3 = s[-1] / s[-64] - 1.0
    r4 = s[-1] / s[-85] - 1.0
    r2_3 = _r2_window(s, 63)
    r2_4 = _r2_window(s, 84)
    rets = s[1:] / s[:-1] - 1.0
    vol60 = float(np.std(rets[-60:], ddof=1) * np.sqrt(252.0))
    expected = (0.6 * r3 + 0.4 * r4) * (0.6 * r2_3 + 0.4 * r2_4) / max(vol60, 0.15)
    assert got.loc[sym, "FMS_RAW"] == pytest.approx(expected, rel=1e-9, abs=1e-12)
    assert got.loc[sym, "FMS"] == pytest.approx(STEP25_SCALE_K[STEP25_M4] * expected, rel=1e-9)


def _feature_row(**kw) -> dict:
    row = {
        "R_3M": 0.18, "R_4M": 0.24, "R_6M": 0.32,
        "R2_3M": 0.65, "R2_4M": 0.68, "R2_6M": 0.72,
        "Vol60_Ann": 0.32, "CHOP_RATIO": 1.4, "UNDER_EMA20_DAYS": 14.0,
        "POST_SPIKE_STALL": 0.0, "DD_RECOVERY": 0.75, "SEG_RET_21_63": 0.09,
    }
    row.update(kw)
    return row


@pytest.mark.parametrize("fid", STEP25_FORMULA_IDS)
def test_zero_baseline_and_horizon_fallbacks(fid):
    flat = _feature_row(R_3M=0.0, R_4M=0.0, R_6M=0.0, SEG_RET_21_63=0.0, Vol60_Ann=0.02)
    falling = _feature_row(R_3M=-0.05, R_4M=-0.06, R_6M=-0.08, SEG_RET_21_63=-0.02)
    missing = _feature_row(R_4M=np.nan, R2_4M=np.nan, R_6M=np.nan, R2_6M=np.nan)
    filled = _feature_row(R_4M=0.18, R2_4M=0.65, R_6M=0.18, R2_6M=0.65)
    df = pd.DataFrame([flat, falling, missing, filled], index=list("abcd"))
    s = score_step25_raw(fid, df)
    assert s["a"] == pytest.approx(0.0, abs=1e-15)
    assert s["b"] < 0.0
    assert s["c"] == pytest.approx(s["d"], abs=1e-15)
    nan_df = pd.DataFrame([{k: np.nan for k in _feature_row()}], index=["x"])
    assert np.isfinite(score_step25_raw(fid, nan_df).to_numpy()).all()


@pytest.mark.parametrize("fid", (PRODUCTION_FORMULA_ID, *STEP25_FORMULA_IDS))
def test_no_lookahead_future_bars_and_fx_ignored(tmp_path, fid):
    storage, syms, (usd, jpy, hkd) = build_trend_world(tmp_path / "world")
    asof = pd.Timestamp("2024-06-28")
    dm = {s: storage.load_data(s)[lambda d: d.index <= asof] for s in syms}
    base = FMSCalculator.calculate_fms(
        dm, fx_usdkrw=usd, fx_jpykrw=jpy, fx_hkdkrw=hkd, formula_id=fid
    )
    rng = np.random.default_rng(7)

    def _shock(fx: pd.Series) -> pd.Series:
        out = fx.copy()
        fut = out.index > asof
        out[fut] = out[fut] * rng.uniform(0.5, 1.5, int(fut.sum()))
        return out

    shocked = FMSCalculator.calculate_fms(
        dm, fx_usdkrw=_shock(usd), fx_jpykrw=_shock(jpy), fx_hkdkrw=_shock(hkd), formula_id=fid
    )
    pd.testing.assert_frame_equal(base, shocked, check_exact=True)
