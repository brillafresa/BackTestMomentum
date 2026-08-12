"""L3 formulas: finite scores; new feature columns present on fixture panel."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.logic.fms_features import (
    PRODUCTION_ALIVE_PULLBACK_PARAMS,
    PRODUCTION_FMS_COLUMNS,
    score_alive_pullback_from_params,
)
from src.logic.fms_lab.formulas_l3 import (
    L3_EXTRA_COLUMNS,
    L3_FORMULA_IDS,
    l3_params,
    score_l3,
)
from tests.harness import mock_fx, mock_storage
from src.logic.fms_lab.panels import build_asof_feature_rows


def _toy_features(n: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    cols = list(PRODUCTION_FMS_COLUMNS) + list(L3_EXTRA_COLUMNS)
    data = {}
    for c in cols:
        if c == "PRIOR_SUPPORT_SIGN":
            data[c] = rng.choice([0.0, 1.0], size=n)
        elif "FRAC" in c or "SHARE" in c or "UP_DAYS" in c:
            data[c] = rng.uniform(0.0, 1.0, size=n)
        elif c == "WORST_LOG_RETURN_20D":
            data[c] = -rng.uniform(0.01, 0.08, size=n)
        else:
            data[c] = rng.normal(0.02, 0.05, size=n)
    return pd.DataFrame(data, index=[f"T{i}" for i in range(n)])


def test_l3_formulas_finite_and_distinct() -> None:
    feats = _toy_features()
    base = score_alive_pullback_from_params(feats, PRODUCTION_ALIVE_PULLBACK_PARAMS)
    assert len(L3_FORMULA_IDS) == 3
    for fid in L3_FORMULA_IDS:
        s = score_l3(fid, feats, l3_params())
        assert s.notna().all()
        assert np.isfinite(s.to_numpy()).all()
        assert not np.allclose(s.to_numpy(), base.to_numpy())


def test_l3_features_on_fixture_panel() -> None:
    storage = mock_storage()
    usd, jpy, hkd = mock_fx()
    data_map = {}
    for t in ["VOO", "QQQ", "MOCKA", "005930.KS"]:
        df = storage.load_data(t)
        if df is not None:
            df = df.copy()
            df.index = pd.to_datetime(df.index)
            data_map[t] = df
    asof = max(df.index.max() for df in data_map.values()) - pd.Timedelta(days=30)
    asof = pd.Timestamp(asof)
    fms_df = build_asof_feature_rows(
        data_map, asof, fx_usdkrw=usd, fx_jpykrw=jpy, fx_hkdkrw=hkd
    )
    assert not fms_df.empty
    for col in ("EXT_FROM_HIGH_21", "NEG_DAY_FRAC_10D", "CHOP_RATIO"):
        assert col in fms_df.columns
