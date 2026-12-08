"""Step 2.5 regime-invariant FMS candidates for the full-portfolio simulator (opt-in, v1.21.0).

Ported verbatim from the FMS selection lab (``research/fms_lab/step25_formulas.py``) so that
``src`` never imports the untracked research tree:

- ``step25_m4_r3m_r4m_bridge``: ``(0.6 R_3M + 0.4 R_4M) (0.6 R2_3M + 0.4 R2_4M) / V``
- ``step25_s1_invariant_core``: ``M1 * (1 + 0.35 DDREC) / ((1 + 0.08 CHOP)(1 + 0.006 U20)(1 + 8 STALL))``
- ``step25_q4_mid_support``: ``(0.4 R_3M + 0.4 R_6M + 0.2 SEG_RET_21_63) sqrt(R2_3M R2_4M) / V``

with ``V = max(Vol60_Ann, 0.15)`` and ``M1 = (0.5 R_3M + 0.5 R_6M)(0.5 R2_3M + 0.5 R2_6M) / V``.

The simulator's absolute cuts (exit 1.5, ACCUM 4.5 / 7.5) were set for ``alive_pullback_v5``;
raw candidate scores live on a ~-1..+3 scale, so ``FMS = k * raw`` with a single positive ``k``
per formula, frozen from 2018-2022 tradeable panel rows only (balanced log-error of the 4.5 and
7.5 pass rates vs production). Ranks are unaffected by ``k``.

Never used unless a ``step25_*`` formula id is explicitly selected. Does not touch
``alive_pullback_v5`` / ``fms_features.py`` / ``fms_indicators.py``.
"""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import linregress

from src.logic.fms_indicators import last_vol_annualized, returns_pct

STEP25_M4 = "step25_m4_r3m_r4m_bridge"
STEP25_S1 = "step25_s1_invariant_core"
STEP25_Q4 = "step25_q4_mid_support"

# Frozen from research_panel.parquet, tradeable & asof < 2023-01-01 (Step 3B calibration).
STEP25_SCALE_K: Dict[str, float] = {
    STEP25_M4: 6.234,
    STEP25_S1: 4.847,
    STEP25_Q4: 6.039,
}
STEP25_FORMULA_IDS: Sequence[str] = tuple(STEP25_SCALE_K)

HORIZON_DAYS_6M = 126
VOL60_WINDOW = 60
STEP25_EXTRA_COLUMNS: Sequence[str] = ("R_6M", "R2_4M", "R2_6M", "Vol60_Ann")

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

Prepared = Dict[str, np.ndarray]


def is_step25_formula(formula_id: Optional[str]) -> bool:
    return bool(formula_id) and str(formula_id) in STEP25_SCALE_K


def step25_fingerprint_params(formula_id: str) -> Dict[str, float]:
    """Scorer params embedded in run fingerprints (only ``k`` varies per id)."""
    return {"k": float(STEP25_SCALE_K[formula_id])}


def r_squared_window(prices_krw: pd.DataFrame, window: int) -> pd.Series:
    """Log-ratio R² over the last ``window`` valid bars (``r_squared_3m`` generalized)."""
    r2: Dict[str, float] = {}
    for col in prices_krw.columns:
        s = prices_krw[col].dropna()
        if len(s) < window:
            r2[col] = np.nan
            continue
        recent = s.tail(window)
        if len(recent) < 2:
            r2[col] = np.nan
            continue
        ratio = recent / recent.iloc[0]
        log_returns = np.log(ratio.where(ratio > 0))
        valid = log_returns.notna().values
        if valid.sum() < 2:
            r2[col] = np.nan
            continue
        x = np.flatnonzero(valid)
        y = log_returns.values[valid]
        try:
            r2[col] = linregress(x, y).rvalue ** 2
        except Exception:
            r2[col] = np.nan
    return pd.Series(r2, dtype=float)


def step25_extra_features(prices_krw: pd.DataFrame) -> pd.DataFrame:
    """6M return, 4M/6M R² and 60d annualized vol on the harmonized KRW panel (<= as-of only)."""
    if prices_krw is None or prices_krw.empty:
        return pd.DataFrame(columns=list(STEP25_EXTRA_COLUMNS))
    return pd.concat(
        [
            returns_pct(prices_krw, HORIZON_DAYS_6M).rename("R_6M"),
            r_squared_window(prices_krw, 84).rename("R2_4M"),
            r_squared_window(prices_krw, HORIZON_DAYS_6M).rename("R2_6M"),
            last_vol_annualized(prices_krw, VOL60_WINDOW).rename("Vol60_Ann"),
        ],
        axis=1,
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
    return (
        (0.5 * p["R_3M"] + 0.5 * p["R_6M"])
        * (0.5 * p["R2_3M"] + 0.5 * p["R2_6M"])
        / p["V"]
    )


def _core_m4(p: Prepared) -> np.ndarray:
    return (
        (0.6 * p["R_3M"] + 0.4 * p["R_4M"])
        * (0.6 * p["R2_3M"] + 0.4 * p["R2_4M"])
        / p["V"]
    )


def _core_s1(p: Prepared) -> np.ndarray:
    b_inv = 1.0 + 0.35 * p["DDREC"]
    d_inv = (
        (1.0 + 0.08 * p["CHOP"])
        * (1.0 + 0.006 * p["U20"])
        * (1.0 + 8.0 * p["STALL"])
    )
    return _m1(p) * (b_inv / d_inv)


def _core_q4(p: Prepared) -> np.ndarray:
    num = (0.4 * p["R_3M"] + 0.4 * p["R_6M"] + 0.2 * p["SEG_RET_21_63"]) * np.sqrt(
        p["R2_3M"] * p["R2_4M"]
    )
    return num / p["V"]


_CORES: Mapping[str, Callable[[Prepared], np.ndarray]] = {
    STEP25_M4: _core_m4,
    STEP25_S1: _core_s1,
    STEP25_Q4: _core_q4,
}


def score_step25_raw(formula_id: str, features: pd.DataFrame) -> pd.Series:
    """Unscaled candidate score (0 at zero return; negative on falling names)."""
    if formula_id not in _CORES:
        raise KeyError(f"Unknown Step 2.5 formula id: {formula_id}")
    return pd.Series(
        _CORES[formula_id](_prep(features)),
        index=features.index,
        name="FMS_RAW",
        dtype=np.float64,
    )


def score_step25(formula_id: str, features: pd.DataFrame) -> pd.Series:
    """Simulator FMS: ``k * raw`` on the production absolute-cut scale."""
    return (STEP25_SCALE_K[formula_id] * score_step25_raw(formula_id, features)).rename("FMS")
