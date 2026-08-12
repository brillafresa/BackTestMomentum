"""L2 formula scorers: finite scores, distinct from production on sample panel."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.logic.fms_features import (
    PRODUCTION_ALIVE_PULLBACK_PARAMS,
    PRODUCTION_FMS_COLUMNS,
    score_alive_pullback_from_params,
)
from src.logic.fms_lab.formulas_l2 import L2_FORMULA_IDS, score_l2


def _toy_features(n: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = {}
    for c in PRODUCTION_FMS_COLUMNS:
        if c == "PRIOR_SUPPORT_SIGN":
            data[c] = rng.choice([0.0, 1.0], size=n)
        elif "SHARE" in c or "UP_DAYS" in c:
            data[c] = rng.uniform(0.0, 1.0, size=n)
        else:
            data[c] = rng.normal(0.0, 0.05, size=n)
    return pd.DataFrame(data, index=[f"T{i}" for i in range(n)])


def test_l2_formulas_finite_and_distinct() -> None:
    feats = _toy_features()
    base = score_alive_pullback_from_params(feats, PRODUCTION_ALIVE_PULLBACK_PARAMS)
    assert len(L2_FORMULA_IDS) == 3
    for fid in L2_FORMULA_IDS:
        s = score_l2(fid, feats)
        assert s.notna().all()
        assert np.isfinite(s.to_numpy()).all()
        # Structural change should not be bitwise-identical to v5 on random panel
        assert not np.allclose(s.to_numpy(), base.to_numpy())
