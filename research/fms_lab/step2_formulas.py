"""Step 2 interpretable nonlinear FMS candidates (3 anchors + Families A-E).

Only power/root (diminishing returns), multiplicative interactions, ``softplus`` and
continuous denominator damping are used — no piecewise if-else tiers, no ML.

Units (measured on the tradeable Train+Val panel):
  - ``MaxDD_*`` is in percent (``-11.1`` = -11.1%) -> divided by 100.
  - ``DOWNSIDE_RMS_20D`` is already annualized -> no extra ``sqrt(252)``.
  - ``EXT_FROM_HIGH_21`` is pullback depth from the 21d high (>= 0), not overheat.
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

FormulaFunc = Callable[[pd.DataFrame], pd.Series]

VOL_FLOOR = 0.15
SOFTPLUS_BETA = 8.0

NEUTRAL_FILLS: Dict[str, float] = {
    "R_3M": 0.0,
    "R2_3M": 0.5,
    "Vol60_Ann": 0.30,
    "MaxDD_3M": -11.0,
    "DOWNSIDE_RMS_20D": 0.17,
    "VOL_ASYMMETRY_20D": 0.0,
    "CHOP_RATIO": 1.5,
    "EXT_FROM_HIGH_21": 0.0,
    "AboveEMA50": 0.0,
    "SEG_RET_0_5": 0.0,
    "SEG_RET_5_21": 0.0,
    "RECENT_JUMP_SHARE_5D": 0.5,
    "STALE_AFTER_RUN": 0.0,
    "TREND_EFFICIENCY_REWARD_15D": 0.0,
    "PRIOR_SUPPORT_SIGN": 0.5,
}

SIX_MONTH_FALLBACK: Dict[str, str] = {
    "R_6M": "R_3M",
    "R2_6M": "R2_3M",
    "MaxDD_6M": "MaxDD_3M",
}

STEP2_INPUT_COLUMNS = tuple(NEUTRAL_FILLS) + tuple(SIX_MONTH_FALLBACK)


def _sp(x: np.ndarray) -> np.ndarray:
    """``softplus(x, beta=8)``; same formula as ``src.logic.fms_features.softplus_series``."""
    z = np.clip(SOFTPLUS_BETA * x, -40.0, 40.0)
    return np.log1p(np.exp(z)) / SOFTPLUS_BETA


def _raw(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float64)
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _prep(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """inf -> NaN, 6M <- 3M fallback, neutral fills, then domain clips. Output is NaN-free."""
    out: Dict[str, np.ndarray] = {}
    for col, fill in NEUTRAL_FILLS.items():
        arr = _raw(df, col)
        arr[np.isnan(arr)] = fill
        out[col] = arr
    for col_6m, col_3m in SIX_MONTH_FALLBACK.items():
        arr = _raw(df, col_6m)
        miss = np.isnan(arr)
        arr[miss] = out[col_3m][miss]
        out[col_6m] = arr

    out["R2_3M"] = np.clip(out["R2_3M"], 0.0, 1.0)
    out["R2_6M"] = np.clip(out["R2_6M"], 0.0, 1.0)
    out["Vol60_Ann"] = np.maximum(out["Vol60_Ann"], 0.0)
    out["DOWNSIDE_RMS_20D"] = np.maximum(out["DOWNSIDE_RMS_20D"], 0.0)
    out["MaxDD_3M"] = np.minimum(out["MaxDD_3M"], 0.0)
    out["MaxDD_6M"] = np.minimum(out["MaxDD_6M"], 0.0)
    out["CHOP_RATIO"] = np.clip(out["CHOP_RATIO"], 0.0, 5.0)
    out["EXT_FROM_HIGH_21"] = np.maximum(out["EXT_FROM_HIGH_21"], 0.0)
    out["RECENT_JUMP_SHARE_5D"] = np.clip(out["RECENT_JUMP_SHARE_5D"], 0.0, 1.0)
    out["STALE_AFTER_RUN"] = np.maximum(out["STALE_AFTER_RUN"], 0.0)
    out["TREND_EFFICIENCY_REWARD_15D"] = np.clip(out["TREND_EFFICIENCY_REWARD_15D"], 0.0, 1.0)
    out["PRIOR_SUPPORT_SIGN"] = np.clip(out["PRIOR_SUPPORT_SIGN"], 0.0, 1.0)
    return out


def _vol(p: Dict[str, np.ndarray]) -> np.ndarray:
    return np.maximum(p["Vol60_Ann"], VOL_FLOOR)


def _geom_num(p: Dict[str, np.ndarray]) -> np.ndarray:
    """``G = sqrt(sp(R_3M)*sp(R_6M)) * sqrt(R2_3M*R2_6M)``."""
    return np.sqrt(_sp(p["R_3M"]) * _sp(p["R_6M"])) * np.sqrt(p["R2_3M"] * p["R2_6M"])


def _diminishing_num(p: Dict[str, np.ndarray]) -> np.ndarray:
    return (_sp(p["R_3M"]) ** 0.4 * _sp(p["R_6M"]) ** 0.4) * np.sqrt(p["R2_3M"] * p["R2_6M"])


def _overheat(p: Dict[str, np.ndarray]) -> np.ndarray:
    """``H = 1 + 4*sp(SEG_RET_0_5 - 0.08) + 1.5*sp(RECENT_JUMP_SHARE_5D - 0.55)``."""
    return (
        1.0
        + 4.0 * _sp(p["SEG_RET_0_5"] - 0.08)
        + 1.5 * _sp(p["RECENT_JUMP_SHARE_5D"] - 0.55)
    )


def _stale_damp(p: Dict[str, np.ndarray]) -> np.ndarray:
    return 1.0 + 50.0 * p["STALE_AFTER_RUN"]


Prepared = Dict[str, np.ndarray]
CoreFunc = Callable[[Prepared, pd.DataFrame], np.ndarray]
_PROD_KEY = "__prod_alive_pullback_v5__"


def _prod_score(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    if _PROD_KEY not in p:
        prod = pd.to_numeric(score_prod_alive_pullback_v5(df), errors="coerce").to_numpy(
            dtype=np.float64, copy=True
        )
        p[_PROD_KEY] = prod
    return p[_PROD_KEY]


def _a2(p: Prepared) -> np.ndarray:
    return _geom_num(p) / _vol(p)


def _e1(p: Prepared) -> np.ndarray:
    p_down = 1.0 + 1.0 * p["DOWNSIDE_RMS_20D"] + 1.5 * np.abs(p["MaxDD_3M"]) / 100.0
    return _diminishing_num(p) / (_vol(p) * p_down * _overheat(p) * _stale_damp(p))


def _core_a1(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    num = (0.5 * _sp(p["R_3M"]) + 0.5 * _sp(p["R_6M"])) * (0.5 * p["R2_3M"] + 0.5 * p["R2_6M"])
    return num / _vol(p)


def _core_a2(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    return _a2(p)


def _core_a3(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    return _geom_num(p) / _vol(p) ** 1.25


def _core_b1(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    return _geom_num(p) / (_vol(p) * (1.0 + 2.0 * p["DOWNSIDE_RMS_20D"]))


def _core_b2(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    pen = 1.0 + 3.0 * np.abs(p["MaxDD_3M"]) / 100.0 + 1.5 * np.abs(p["MaxDD_6M"]) / 100.0
    return _geom_num(p) / (_vol(p) * pen)


def _core_b3(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    return _geom_num(p) / (_vol(p) * (1.0 + 3.0 * _sp(-p["VOL_ASYMMETRY_20D"])))


def _core_c1(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    return _diminishing_num(p) / _vol(p)


def _core_c2(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    return _geom_num(p) / (_vol(p) * _overheat(p))


def _core_c3(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    denom = (
        _overheat(p)
        + 3.0 * _sp(p["SEG_RET_5_21"] - 0.15)
        + 2.0 * _sp(p["EXT_FROM_HIGH_21"] - 0.10)
    )
    return _geom_num(p) / (_vol(p) * denom)


def _core_d1(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    return (
        _a2(p)
        * (1.0 + 1.0 * _sp(p["TREND_EFFICIENCY_REWARD_15D"]))
        / (1.0 + 0.25 * p["CHOP_RATIO"])
    )


def _core_d2(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    return _a2(p) / _stale_damp(p)


def _core_d3(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    return _a2(p) * (0.5 + 0.5 * p["PRIOR_SUPPORT_SIGN"]) * (1.0 + 3.0 * _sp(p["AboveEMA50"]))


def _core_e1(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    return _e1(p)


def _core_e2(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    return (
        _e1(p)
        * (1.0 + 1.0 * _sp(p["TREND_EFFICIENCY_REWARD_15D"]))
        * (1.0 + 3.0 * _sp(p["AboveEMA50"]))
    )


def _core_e3(p: Prepared, df: pd.DataFrame) -> np.ndarray:
    prod = _prod_score(p, df).copy()
    prod[~np.isfinite(prod)] = 0.0
    return _sp(prod) ** 0.7 / (_vol(p) * _overheat(p))


CANDIDATE_CORES: Dict[str, CoreFunc] = {
    "A1_blend_sharpe_3m6m": _core_a1,
    "A2_geom_sharpe_3m6m": _core_a2,
    "A3_geom_vol_p125": _core_a3,
    "B1_downside_rms": _core_b1,
    "B2_maxdd_penalty": _core_b2,
    "B3_asym_vol": _core_b3,
    "C1_diminishing_ret": _core_c1,
    "C2_overheat_damp": _core_c2,
    "C3_heat_pullback_damp": _core_c3,
    "D1_eff_chop": _core_d1,
    "D2_stale_guard": _core_d2,
    "D3_ema_support": _core_d3,
    "E1_steady_compounder": _core_e1,
    "E2_steady_compounder_plus": _core_e2,
    "E3_prod_v5_vol_tamed": _core_e3,
}


def _make_formula(name: str, core: CoreFunc) -> FormulaFunc:
    def _score(df: pd.DataFrame) -> pd.Series:
        return pd.Series(core(_prep(df), df), index=df.index, name=name, dtype=np.float64)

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

STEP2_FORMULAS: Dict[str, FormulaFunc] = {**ANCHOR_FORMULAS, **CANDIDATE_FORMULAS}


def score_step2_formulas(
    df: pd.DataFrame,
    formula_names: Optional[Sequence[str]] = None,
) -> Dict[str, pd.Series]:
    """Score many formulas sharing one ``_prep`` pass and one production-score evaluation."""
    names = list(formula_names) if formula_names else list(STEP2_FORMULAS)
    unknown = [n for n in names if n not in STEP2_FORMULAS]
    if unknown:
        raise KeyError(f"Unknown Step 2 formulas: {unknown}")
    p: Optional[Prepared] = None
    out: Dict[str, pd.Series] = {}
    for name in names:
        if name in CANDIDATE_CORES:
            if p is None:
                p = _prep(df)
            vals = CANDIDATE_CORES[name](p, df)
            out[name] = pd.Series(vals, index=df.index, name=name, dtype=np.float64)
        elif name == "prod_alive_pullback_v5":
            if p is None:
                p = _prep(df)
            out[name] = pd.Series(_prod_score(p, df), index=df.index, name=name, dtype=np.float64)
        else:
            out[name] = STEP2_FORMULAS[name](df)
    return out


