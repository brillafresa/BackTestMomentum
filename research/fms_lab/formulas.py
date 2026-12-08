"""Candidate FMS formulas for Step 1 fast cross-sectional evaluation.

All formulas accept a ``tradeable == True`` panel DataFrame and return a float
``pd.Series`` aligned to ``panel.index`` without modifying ``src/``.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from src.logic.fms_features import (
    CASH_GATED_AXES,
    FEATURE_DIRECTION,
    LEGACY_SPARSE_FMS_COLUMNS,
    LEGACY_SPARSE_FMS_WEIGHTS,
    cash_like_strength,
    score_production_fms_features,
)

FormulaFunc = Callable[[pd.DataFrame], pd.Series]


def _clean_col(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float64)
    arr = df[col].to_numpy(dtype=np.float64, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def score_prod_alive_pullback_v5(df: pd.DataFrame) -> pd.Series:
    """1. Current production v5 alive_pullback formula (delegates to src/logic/fms_features.py)."""
    return score_production_fms_features(df).astype(float).rename("prod_alive_pullback_v5")


def score_legacy_sparse_v47_panel(df: pd.DataFrame) -> pd.Series:
    """2. Legacy v4.6-v4.7 sparse-linear + cash-like gate, cross-sectional Z per date ``asof``."""
    if df.empty:
        return pd.Series(dtype=float, index=df.index, name="legacy_sparse_v47")

    missing = [c for c in LEGACY_SPARSE_FMS_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"legacy_sparse_v47 missing columns: {missing}")

    strength = cash_like_strength(df).to_numpy(dtype=np.float64)
    keep = np.clip(1.0 - strength, 0.0, 1.0)

    cols = list(LEGACY_SPARSE_FMS_COLUMNS)
    mat = np.column_stack([_clean_col(df, c) for c in cols])
    weights = np.array([LEGACY_SPARSE_FMS_WEIGHTS[c] * float(FEATURE_DIRECTION[c]) for c in cols], dtype=np.float64)
    gated_mask = np.array([c in CASH_GATED_AXES for c in cols], dtype=bool)

    out = np.zeros(len(df), dtype=np.float64)
    asof_codes, _ = pd.factorize(df["asof"], sort=False)

    for code in range(int(asof_codes.max()) + 1 if len(asof_codes) else 0):
        idx = np.flatnonzero(asof_codes == code)
        if len(idx) == 0:
            continue
        sub = mat[idx]  # (M, 10)
        keep_sub = keep[idx]
        day_total = np.zeros(len(idx), dtype=np.float64)

        for j in range(len(cols)):
            col_vals = sub[:, j]
            valid = col_vals[~np.isnan(col_vals)]
            if len(valid) < 2:
                continue
            med = float(np.median(valid))
            mean = float(valid.mean())
            scale = float(valid.std(ddof=0))
            if not np.isfinite(scale) or scale <= 1e-12:
                continue
            filled = np.where(np.isnan(col_vals), med, col_vals)
            z = np.clip((filled - mean) / scale, -4.0, 4.0)
            raw = weights[j] * z
            if gated_mask[j]:
                raw = np.minimum(raw, 0.0) + keep_sub * np.maximum(raw, 0.0)
            day_total += raw

        out[idx] = day_total

    return pd.Series(out, index=df.index, dtype=float, name="legacy_sparse_v47")


def score_base_r3m_x_r2(df: pd.DataFrame) -> pd.Series:
    """3. Simple 3M momentum x smoothness: ``max(R_3M, 0) * R2_3M``."""
    r = _clean_col(df, "R_3M")
    r2 = _clean_col(df, "R2_3M")
    val = np.where(np.isnan(r) | np.isnan(r2), np.nan, np.maximum(r, 0.0) * r2)
    return pd.Series(val, index=df.index, dtype=float, name="base_r3m_x_r2")


def score_base_r4m_x_r2(df: pd.DataFrame) -> pd.Series:
    """4. Simple 4M momentum x smoothness: ``max(R_4M, 0) * R2_4M``."""
    r = _clean_col(df, "R_4M")
    r2 = _clean_col(df, "R2_4M")
    val = np.where(np.isnan(r) | np.isnan(r2), np.nan, np.maximum(r, 0.0) * r2)
    return pd.Series(val, index=df.index, dtype=float, name="base_r4m_x_r2")


def score_base_r6m_x_r2(df: pd.DataFrame) -> pd.Series:
    """5. Simple 6M momentum x smoothness: ``max(R_6M, 0) * R2_6M``."""
    r = _clean_col(df, "R_6M")
    r2 = _clean_col(df, "R2_6M")
    val = np.where(np.isnan(r) | np.isnan(r2), np.nan, np.maximum(r, 0.0) * r2)
    return pd.Series(val, index=df.index, dtype=float, name="base_r6m_x_r2")


def score_base_sharpe_3m(df: pd.DataFrame) -> pd.Series:
    """6. Vol-adjusted 3M trend: ``(R_3M / max(Vol60_Ann, 0.15)) * R2_3M``."""
    r = _clean_col(df, "R_3M")
    v60 = _clean_col(df, "Vol60_Ann")
    r2 = _clean_col(df, "R2_3M")
    bad = np.isnan(r) | np.isnan(v60) | np.isnan(r2)
    denom = np.where(np.isnan(v60), 0.15, np.maximum(v60, 0.15))
    val = np.where(bad, np.nan, (r / denom) * r2)
    return pd.Series(val, index=df.index, dtype=float, name="base_sharpe_3m")


def score_base_sharpe_6m(df: pd.DataFrame) -> pd.Series:
    """7. Vol-adjusted 6M trend: ``(R_6M / max(Vol60_Ann, 0.15)) * R2_6M``."""
    r = _clean_col(df, "R_6M")
    v60 = _clean_col(df, "Vol60_Ann")
    r2 = _clean_col(df, "R2_6M")
    bad = np.isnan(r) | np.isnan(v60) | np.isnan(r2)
    denom = np.where(np.isnan(v60), 0.15, np.maximum(v60, 0.15))
    val = np.where(bad, np.nan, (r / denom) * r2)
    return pd.Series(val, index=df.index, dtype=float, name="base_sharpe_6m")


BASELINE_FORMULAS: Dict[str, FormulaFunc] = {
    "prod_alive_pullback_v5": score_prod_alive_pullback_v5,
    "legacy_sparse_v47": score_legacy_sparse_v47_panel,
    "base_r3m_x_r2": score_base_r3m_x_r2,
    "base_r4m_x_r2": score_base_r4m_x_r2,
    "base_r6m_x_r2": score_base_r6m_x_r2,
    "base_sharpe_3m": score_base_sharpe_3m,
    "base_sharpe_6m": score_base_sharpe_6m,
}

REQUIRED_FORMULA_COLUMNS = tuple(
    dict.fromkeys(
        [
            "SEG_RET_0_5",
            "SEG_RET_5_21",
            "SEG_RET_21_63",
            "R_3M",
            "PRIOR_SUPPORT_SIGN",
            "MID_DIP_RECOVERY",
            "STALE_AFTER_RUN",
            "RECENT_UP_DAYS_5D",
            "RECENT_JUMP_SHARE_5D",
            "R2_3M",
            "TREND_EFFICIENCY_REWARD_15D",
            *LEGACY_SPARSE_FMS_COLUMNS,
            "Vol20_Ann",
            "Vol60_Ann",
            "R_4M",
            "R_6M",
            "R2_4M",
            "R2_6M",
        ]
    )
)


def score_all_formulas(
    panel_tradeable: pd.DataFrame,
    formula_names: Optional[Sequence[str]] = None,
) -> Dict[str, pd.Series]:
    names = list(formula_names) if formula_names is not None else list(BASELINE_FORMULAS.keys())
    return {name: BASELINE_FORMULAS[name](panel_tradeable) for name in names}
