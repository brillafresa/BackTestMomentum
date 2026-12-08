"""Step 2.5 0-preserving regime-invariant nonlinear FMS candidates (3 anchors + 10 candidates).

Eliminates the two Step 2 failure modes:
  1. No ``softplus`` zero-floor: ``R <= 0`` evaluates to ``<= 0`` (``== 0`` at ``R = 0``) so
     flat/defensive ultra-low-volatility ETFs never leapfrog genuine uptrending leaders.
  2. Single volatility denominator ``V = max(Vol60_Ann, 0.15)`` (``V`` or ``V**0.85``), never
     stacked with ``DOWNSIDE_RMS`` or ``MaxDD``.

Quality/risk modifiers use only Train(2018-20) & Val(2021-22) sign-consistent features, with
scale constants normalized to ``[1.0, 1.6]`` standalone / ``[1.0, 1.4]`` composite from
measured panel quantiles:
  - ``UNDER_EMA20_DAYS``: 60d window (``0..60``, p50=22, p90=42, p99=55) -> ``clip(0, 60)``
  - ``POST_SPIKE_STALL``: ``ret^2`` scale (61% zero, p90=0.0111, p99=0.0457) -> ``clip(0, 0.05)``
  - ``DD_RECOVERY``: ``[0, 1]`` (p50=0.60, p90=1.00) -> ``clip(0, 1)``
  - ``CHOP_RATIO``: ``Vol20 / (|R_3M| + 0.05)`` (p50=1.53, p90=3.82) -> ``clip(0, 5)``
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from research.fms_lab.formulas import (
    score_base_sharpe_3m,
    score_base_sharpe_6m,
    score_prod_alive_pullback_v5,
)
from src.logic.fms_features import PRODUCTION_FMS_COLUMNS

FormulaFunc = Callable[[pd.DataFrame], pd.Series]
Prepared = Dict[str, np.ndarray]
CoreFunc = Callable[[Prepared], np.ndarray]

VOL_FLOOR = 0.15

NEUTRAL_FILLS: Dict[str, float] = {
    "R_3M": 0.0,
    "R2_3M": 0.5,
    "Vol60_Ann": 0.30,
    "CHOP_RATIO": 1.5,
    "UNDER_EMA20_DAYS": 22.0,
    "POST_SPIKE_STALL": 0.0,
    "DD_RECOVERY": 0.60,
    "SEG_RET_21_63": 0.0,
}

HORIZON_FALLBACKS: Dict[str, str] = {
    "R_4M": "R_3M",
    "R2_4M": "R2_3M",
    "R_6M": "R_3M",
    "R2_6M": "R2_3M",
}

STEP25_INPUT_COLUMNS = tuple(NEUTRAL_FILLS) + tuple(HORIZON_FALLBACKS)
REQUIRED_STEP25_COLUMNS = tuple(
    dict.fromkeys([*PRODUCTION_FMS_COLUMNS, *STEP25_INPUT_COLUMNS])
)


def _raw(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float64)
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _prep(df: pd.DataFrame) -> Prepared:
    """inf -> NaN, 4M/6M <- 3M fallback, neutral fills, and exact domain clips."""
    out: Prepared = {}
    for col, fill in NEUTRAL_FILLS.items():
        arr = _raw(df, col)
        arr[np.isnan(arr)] = fill
        out[col] = arr
    for col_long, col_base in HORIZON_FALLBACKS.items():
        arr = _raw(df, col_long)
        miss = np.isnan(arr)
        arr[miss] = out[col_base][miss]
        out[col_long] = arr

    out["R2_3M"] = np.clip(out["R2_3M"], 0.0, 1.0)
    out["R2_4M"] = np.clip(out["R2_4M"], 0.0, 1.0)
    out["R2_6M"] = np.clip(out["R2_6M"], 0.0, 1.0)
    out["V"] = np.maximum(out["Vol60_Ann"], VOL_FLOOR)
    out["CHOP"] = np.clip(out["CHOP_RATIO"], 0.0, 5.0)
    out["U20"] = np.clip(out["UNDER_EMA20_DAYS"], 0.0, 60.0)
    out["STALL"] = np.clip(out["POST_SPIKE_STALL"], 0.0, 0.05)
    out["DDREC"] = np.clip(out["DD_RECOVERY"], 0.0, 1.0)
    return out


def _m1(p: Prepared) -> np.ndarray:
    if "_m1" not in p:
        p["_m1"] = (
            (0.5 * p["R_3M"] + 0.5 * p["R_6M"])
            * (0.5 * p["R2_3M"] + 0.5 * p["R2_6M"])
            / p["V"]
        )
    return p["_m1"]


def _m3(p: Prepared) -> np.ndarray:
    if "_m3" not in p:
        r3p = np.maximum(p["R_3M"], 0.0)
        r6p = np.maximum(p["R_6M"], 0.0)
        num = (0.5 * (r3p ** 0.75) + 0.5 * (r6p ** 0.75)) * np.sqrt(p["R2_3M"] * p["R2_6M"])
        p["_m3"] = num / (p["V"] ** 0.85)
    return p["_m3"]


def _inv_scale(p: Prepared) -> np.ndarray:
    if "_inv_scale" not in p:
        b_inv = 1.0 + 0.35 * p["DDREC"]
        d_inv = (
            (1.0 + 0.08 * p["CHOP"])
            * (1.0 + 0.006 * p["U20"])
            * (1.0 + 8.0 * p["STALL"])
        )
        p["_inv_scale"] = b_inv / d_inv
    return p["_inv_scale"]


def _core_m1(p: Prepared) -> np.ndarray:
    return _m1(p)


def _core_m2(p: Prepared) -> np.ndarray:
    r3p = np.maximum(p["R_3M"], 0.0)
    r6p = np.maximum(p["R_6M"], 0.0)
    return np.sqrt(r3p * r6p) * np.sqrt(p["R2_3M"] * p["R2_6M"]) / p["V"]


def _core_m3(p: Prepared) -> np.ndarray:
    return _m3(p)


def _core_m4(p: Prepared) -> np.ndarray:
    return (
        (0.6 * p["R_3M"] + 0.4 * p["R_4M"])
        * (0.6 * p["R2_3M"] + 0.4 * p["R2_4M"])
        / p["V"]
    )


def _core_q1(p: Prepared) -> np.ndarray:
    return _m1(p) / (1.0 + 0.12 * p["CHOP"])


def _core_q2(p: Prepared) -> np.ndarray:
    return _m1(p) / (1.0 + 0.010 * p["U20"])


def _core_q3(p: Prepared) -> np.ndarray:
    return _m1(p) * (1.0 + 0.50 * p["DDREC"]) / (1.0 + 12.0 * p["STALL"])


def _core_q4(p: Prepared) -> np.ndarray:
    num = (0.4 * p["R_3M"] + 0.4 * p["R_6M"] + 0.2 * p["SEG_RET_21_63"]) * np.sqrt(
        p["R2_3M"] * p["R2_4M"]
    )
    return num / p["V"]


def _core_s1(p: Prepared) -> np.ndarray:
    return _m1(p) * _inv_scale(p)


def _core_s2(p: Prepared) -> np.ndarray:
    return _m3(p) * _inv_scale(p)


CANDIDATE_CORES: Dict[str, CoreFunc] = {
    "M1_clean_blend_3m6m": _core_m1,
    "M2_clean_geom_3m6m": _core_m2,
    "M3_diminish_p75": _core_m3,
    "M4_r3m_r4m_bridge": _core_m4,
    "Q1_chop_guard": _core_q1,
    "Q2_ema20_guard": _core_q2,
    "Q3_stall_and_ddrec": _core_q3,
    "Q4_mid_support": _core_q4,
    "S1_invariant_core": _core_s1,
    "S2_invariant_diminish": _core_s2,
}


def _make_formula(name: str, core: CoreFunc) -> FormulaFunc:
    def _score(df: pd.DataFrame) -> pd.Series:
        return pd.Series(core(_prep(df)), index=df.index, name=name, dtype=np.float64)

    _score.__name__ = f"score_{name}"
    return _score


ANCHOR_FORMULAS: Dict[str, FormulaFunc] = {
    "prod_alive_pullback_v5": score_prod_alive_pullback_v5,
    "base_sharpe_3m": score_base_sharpe_3m,
    "base_sharpe_6m": score_base_sharpe_6m,
}

CANDIDATE_FORMULAS: Dict[str, FormulaFunc] = {
    name: _make_formula(name, core) for name, core in CANDIDATE_CORES.items()
}

STEP25_FORMULAS: Dict[str, FormulaFunc] = {**ANCHOR_FORMULAS, **CANDIDATE_FORMULAS}


def score_step25_formulas(
    df: pd.DataFrame,
    formula_names: Optional[Sequence[str]] = None,
) -> Dict[str, pd.Series]:
    """Score Step 2.5 formulas sharing a single ``_prep`` pass across all candidates."""
    names = list(formula_names) if formula_names else list(STEP25_FORMULAS)
    unknown = [n for n in names if n not in STEP25_FORMULAS]
    if unknown:
        raise KeyError(f"Unknown Step 2.5 formulas: {unknown}")
    p: Optional[Prepared] = None
    out: Dict[str, pd.Series] = {}
    for name in names:
        if name in CANDIDATE_CORES:
            if p is None:
                p = _prep(df)
            out[name] = pd.Series(
                CANDIDATE_CORES[name](p), index=df.index, name=name, dtype=np.float64
            )
        else:
            out[name] = STEP25_FORMULAS[name](df)
    return out
