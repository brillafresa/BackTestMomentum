"""Pure per-symbol as-of feature, eligibility, tradeability, and forward-target extractor.

Designed for multiprocessing over local Parquet files with zero network I/O and
exact (< 1e-12) parity with ``UniverseSimulator`` and ``FMSCalculator``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from research.fms_lab import HARD_STOP_MULT, SUSTAINED_GAIN_MIN_RET
from src.logic.analysis import FMSCalculator
from src.logic.currency import symbol_region
from src.logic.universe import MIN_BARS_BYPASS_MARKETS, MIN_BARS_US

_SQRT_252 = float(np.sqrt(252.0))
_FIVE_DAYS_NS = int(5 * 86_400 * 1_000_000_000)

# Precomputed centered-x vectors and SSX for fast closed-form OLS slope & R^2
_XC_CACHE: Dict[int, Tuple[np.ndarray, float]] = {}


def _get_xc(window: int) -> Tuple[np.ndarray, float]:
    cached = _XC_CACHE.get(window)
    if cached is not None:
        return cached
    xc = np.arange(window, dtype=np.float64) - 0.5 * (window - 1)
    ssx = float(np.dot(xc, xc))
    _XC_CACHE[window] = (xc, ssx)
    return xc, ssx


def _ols_log_slope_r2(arr: np.ndarray) -> Tuple[float, float]:
    """Exact NumPy equivalent of ``fms_features._log_slope_and_r2(series, len(arr))``."""
    w = len(arr)
    if w < 2 or np.any(arr <= 0.0):
        return np.nan, np.nan
    y = np.log(arr)
    xc, ssx = _get_xc(w)
    ym = float(y.mean())
    yc = y - ym
    total = float(np.dot(yc, yc))
    if total == 0.0:
        return 0.0, 1.0
    slope = float(np.dot(yc, xc)) / ssx
    resid_vec = yc - slope * xc
    residual = float(np.dot(resid_vec, resid_vec))
    r2 = max(0.0, 1.0 - residual / total)
    return slope, float(r2)


def _r_squared_window(clean: np.ndarray, window: int) -> float:
    """Exact NumPy equivalent of ``fms_indicators.r_squared_3m`` for arbitrary window."""
    if len(clean) < window:
        return np.nan
    recent = clean[-window:]
    if len(recent) < 2 or recent[0] <= 0.0:
        return np.nan
    ratio = recent / recent[0]
    valid = ratio > 0.0
    n_valid = int(valid.sum())
    if n_valid < 2:
        return np.nan
    if n_valid == window:
        _, r2 = _ols_log_slope_r2(recent)
        return r2
    x = np.flatnonzero(valid).astype(np.float64)
    y = np.log(ratio[valid])
    xc = x - float(x.mean())
    yc = y - float(y.mean())
    denom = float(np.dot(xc, xc) * np.dot(yc, yc))
    if denom <= 0.0:
        return 0.0
    num = float(np.dot(xc, yc))
    return float(max(0.0, min(1.0, (num * num) / denom)))


def _ema_1d(arr: np.ndarray, span: int) -> np.ndarray:
    """Recursive EMA matching ``pd.Series(arr).ewm(span=span, adjust=False).mean()``."""
    out = np.empty(len(arr), dtype=np.float64)
    alpha = 2.0 / (span + 1.0)
    one_minus = 1.0 - alpha
    val = float(arr[0])
    out[0] = val
    for i in range(1, len(arr)):
        val = alpha * float(arr[i]) + one_minus * val
        out[i] = val
    return out


def _consecutive_dir_numpy(arr: np.ndarray, window: int, up: bool) -> int:
    """Exact match to ``fms_features._consecutive_direction`` (note ``flags.iloc[1:]``)."""
    if len(arr) < window + 1:
        return 0
    tail = arr[-(window + 1) :]
    diffs = np.diff(tail)  # length == window
    flags = (diffs > 0.0) if up else (diffs < 0.0)
    run = 0
    best = 0
    for flag in flags[1:]:
        if bool(flag):
            run += 1
            if run > best:
                best = run
        else:
            run = 0
    return int(best)


def _trend_eff_numpy(arr: np.ndarray, window: int) -> float:
    if len(arr) < window + 1:
        return np.nan
    tail = np.diff(np.log(arr[-(window + 1) :]))
    if len(tail) < window:
        return np.nan
    path = float(np.abs(tail).sum())
    return 0.0 if path == 0.0 else float(tail.sum() / path)


def _downside_rms_numpy(arr: np.ndarray, window: int) -> float:
    if len(arr) < 2:
        return np.nan
    rets = np.diff(np.log(arr))[-window:]
    if len(rets) == 0:
        return np.nan
    downside = np.minimum(rets, 0.0)
    return float(np.sqrt(np.mean(downside * downside)) * _SQRT_252)


def _upside_rms_numpy(arr: np.ndarray, window: int) -> float:
    if len(arr) < 2:
        return np.nan
    rets = np.diff(np.log(arr))[-window:]
    if len(rets) == 0:
        return np.nan
    upside = np.maximum(rets, 0.0)
    return float(np.sqrt(np.mean(upside * upside)) * _SQRT_252)


def _stale_age_numpy(visible: np.ndarray) -> float:
    if len(visible) < 25:
        return np.nan
    log_rets = np.diff(np.log(visible))
    if len(log_rets) < 24:
        return np.nan
    tail21 = visible[-21:]
    high_val = float(tail21.max())
    first_idx = int(np.flatnonzero(tail21 >= high_val - 1e-12)[0])
    days_since_high = (len(tail21) - 1) - first_idx
    prior_window = log_rets[-21:-3]
    if len(prior_window) == 0:
        return np.nan
    max_gain = max(float(prior_window.max()), 0.0)
    return float(days_since_high * max_gain)


def _post_spike_stall_numpy(visible: np.ndarray, lookback: int) -> float:
    if len(visible) < lookback or lookback < 19:
        return np.nan
    tail = visible[-lookback:]
    log_p = np.log(tail)
    rises3 = log_p[3:] - log_p[:-3]  # corresponds to indices 3 .. lookback-1
    eligible = rises3[:-15] if len(rises3) > 15 else np.empty(0, dtype=np.float64)
    if len(eligible) == 0:
        return np.nan
    best_rel = int(np.argmax(eligible))
    spike_idx = 3 + best_rel
    spike = max(float(eligible[best_rel]), 0.0)
    progress = float(log_p[-1] - log_p[spike_idx])
    return float(spike * max(-progress, 0.0))


def _max_dd_pct_numpy(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return np.nan
    roll_max = np.maximum.accumulate(arr)
    dd = (arr / roll_max - 1.0) * 100.0
    return float(dd.min())


def _recovery_from_dd_numpy(arr: np.ndarray) -> float:
    if len(arr) < 10:
        return np.nan
    roll_max = np.maximum.accumulate(arr)
    dd = arr / roll_max - 1.0
    trough = float(dd.min())
    if trough >= -0.01:
        return 1.0
    current = float(dd[-1])
    return float((current - trough) / abs(trough))


def _range_compression_numpy(arr: np.ndarray, window: int = 20) -> float:
    if len(arr) < window * 2:
        return np.nan
    recent = arr[-window:]
    prior = arr[-2 * window : -window]
    r_min, p_min = float(recent.min()), float(prior.min())
    if r_min <= 0.0 or p_min <= 0.0:
        return np.nan
    recent_range = float(recent.max() / r_min - 1.0)
    prior_range = float(prior.max() / p_min - 1.0)
    if not np.isfinite(recent_range) or not np.isfinite(prior_range) or prior_range == 0.0:
        return np.nan
    return float(recent_range / prior_range)


def _jump_discontinuity_numpy(visible: np.ndarray, window: int = 63) -> float:
    if len(visible) < 2:
        return np.nan
    rets = np.diff(np.log(visible))[-window:]
    if len(rets) < 20:
        return np.nan
    pos_path = float(np.maximum(rets, 0.0).sum())
    if pos_path <= 0.0:
        return 0.0
    roll3 = rets[:-2] + rets[1:-1] + rets[2:]
    max_3d = max(float(roll3.max()), 0.0)
    concentration = max_3d / pos_path
    eff20 = _trend_eff_numpy(visible, min(20, len(visible) - 1))
    if not np.isfinite(eff20):
        return np.nan
    return float(concentration * max(0.5 - eff20, 0.0))


def _seg_bounds(length: int, start_offset: int, end_offset: int) -> Optional[Tuple[int, int]]:
    if length < 3 or start_offset <= end_offset:
        return None
    s_off = int(min(max(start_offset, 1), length - 1))
    e_off = int(min(max(end_offset, 0), s_off - 1))
    return s_off, e_off


def _seg_ret_numpy(arr: np.ndarray, start_offset: int, end_offset: int) -> float:
    b = _seg_bounds(len(arr), start_offset, end_offset)
    if b is None:
        return np.nan
    s_off, e_off = b
    start = float(arr[-(s_off + 1)])
    end = float(arr[-(e_off + 1)]) if e_off > 0 else float(arr[-1])
    if start <= 0.0 or end <= 0.0:
        return np.nan
    return float(end / start - 1.0)


def _seg_slope_numpy(arr: np.ndarray, start_offset: int, end_offset: int) -> float:
    b = _seg_bounds(len(arr), start_offset, end_offset)
    if b is None:
        return np.nan
    s_off, e_off = b
    seg = arr[-(s_off + 1) : -e_off] if e_off > 0 else arr[-(s_off + 1) :]
    if len(seg) < 3:
        return np.nan
    slope, _ = _ols_log_slope_r2(seg)
    return float(slope) if np.isfinite(slope) else np.nan


def _seg_vol_numpy(arr: np.ndarray, start_offset: int, end_offset: int) -> float:
    b = _seg_bounds(len(arr), start_offset, end_offset)
    if b is None:
        return np.nan
    s_off, e_off = b
    seg = arr[-(s_off + 1) : -e_off] if e_off > 0 else arr[-(s_off + 1) :]
    if len(seg) < 3:
        return np.nan
    rets = np.diff(np.log(seg))
    if len(rets) < 2:
        return np.nan
    return float(rets.std(ddof=0) * _SQRT_252)


def _pct_ret_n(clean: np.ndarray, n: int) -> float:
    if len(clean) <= n:
        return np.nan
    return float(clean[-1] / clean[-(n + 1)] - 1.0)


def _ann_vol_pct(clean: np.ndarray, window: int) -> float:
    if len(clean) < window + 1:
        return np.nan
    tail = clean[-(window + 1) :]
    rets = tail[1:] / tail[:-1] - 1.0
    if len(rets) < window:
        return np.nan
    return float(rets.std(ddof=1) * _SQRT_252)


def _compute_features_from_bday_prefix(clean: np.ndarray, window_days: int = 63) -> Dict[str, float]:
    """Compute all production, legacy v4.7, and 4M/6M extended features from ``clean`` (positive 1D KRW B-day array)."""
    visible = clean[-window_days:] if len(clean) > window_days else clean
    vlen = len(visible)
    ema20 = _ema_1d(visible, 20)
    ema50 = _ema_1d(visible, 50)

    slope10, r2_10 = _ols_log_slope_r2(visible[-min(10, vlen) :])
    slope15, r2_15 = _ols_log_slope_r2(visible[-min(15, vlen) :])
    slope21, r2_21 = _ols_log_slope_r2(visible[-min(21, vlen) :])
    ema_slope3, _ = _ols_log_slope_r2(ema20[-min(4, len(ema20)) :])
    ema_slope10, _ = _ols_log_slope_r2(ema20[-min(10, len(ema20)) :])

    ema_curvature20 = np.nan
    if len(ema20) >= 20:
        prev_sl, _ = _ols_log_slope_r2(ema20[-20:-10])
        rec_sl, _ = _ols_log_slope_r2(ema20[-10:])
        if np.isfinite(prev_sl) and np.isfinite(rec_sl):
            ema_curvature20 = rec_sl - prev_sl

    r3 = float(np.log(visible[-1] / visible[-4])) if vlen > 3 else np.nan
    r5_log = float(np.log(visible[-1] / visible[-6])) if vlen > 5 else np.nan
    r10_log = float(np.log(visible[-1] / visible[-11])) if vlen > 10 else np.nan
    r21_log = float(np.log(visible[-1] / visible[-22])) if vlen > 21 else np.nan
    prior7 = float(np.log(visible[-4] / visible[-11]) / 7.0) if vlen > 10 else np.nan

    price_vs_ema20 = float(visible[-1] / ema20[-1] - 1.0) if ema20[-1] > 0.0 else np.nan
    price_vs_ema50 = float(visible[-1] / ema50[-1] - 1.0) if ema50[-1] > 0.0 else np.nan

    tail60 = visible[-min(60, vlen) :]
    e20_tail = ema20[-min(60, vlen) :]
    mask_under = tail60 < e20_tail
    if mask_under.any():
        rel = tail60[mask_under] / e20_tail[mask_under] - 1.0
        under_depth = float(rel.min())
        under_days = int(mask_under.sum())
    else:
        under_depth = 0.0
        under_days = 0

    below_all = visible < ema20
    under_streak = 0
    for val in below_all[::-1]:
        if not bool(val):
            break
        under_streak += 1

    down_streak = _consecutive_dir_numpy(visible, 5, up=False)
    up_streak = _consecutive_dir_numpy(visible, 5, up=True)

    te10 = _trend_eff_numpy(visible, min(10, vlen))
    te15 = _trend_eff_numpy(visible, min(15, vlen))
    te20 = _trend_eff_numpy(visible, min(20, vlen))

    drms10 = _downside_rms_numpy(visible, min(10, vlen))
    drms20 = _downside_rms_numpy(visible, min(20, vlen))
    urms20 = _upside_rms_numpy(visible, min(20, vlen))
    log_diffs = np.diff(np.log(visible))
    worst20 = float(log_diffs[-min(20, len(log_diffs)) :].min()) if len(log_diffs) else np.nan

    maxdd_3m = _max_dd_pct_numpy(visible)
    maxdd_6m = _max_dd_pct_numpy(clean[-126:]) if len(clean) >= 126 else np.nan
    stale = _stale_age_numpy(visible)
    seg_ret_21_63 = _seg_ret_numpy(visible, 63, 21)
    seg0_5 = _seg_ret_numpy(visible, 5, 0)
    seg5_21 = _seg_ret_numpy(visible, 21, 5)

    rets5 = log_diffs[-min(5, len(log_diffs)) :]
    if len(rets5) >= 3:
        pos5 = np.maximum(rets5, 0.0)
        pos_sum = float(pos5.sum())
        max_pos = float(pos5.max()) if len(pos5) else 0.0
        recent_up_5d = float((rets5 > 0.0).sum())
        recent_jump_5d = float(max_pos / pos_sum) if pos_sum > 1e-12 else np.nan
    else:
        recent_up_5d = np.nan
        recent_jump_5d = np.nan

    mid_dip_rec = (
        float(max(seg0_5, 0.0) * max(-seg5_21, 0.0))
        if np.isfinite(seg0_5) and np.isfinite(seg5_21)
        else np.nan
    )
    if np.isfinite(stale) and np.isfinite(seg_ret_21_63):
        recent_weak = max(0.02 - seg0_5, 0.0) if np.isfinite(seg0_5) else 0.02
        stale_after_run = float(stale * max(seg_ret_21_63, 0.0) * recent_weak)
    else:
        stale_after_run = np.nan

    win21 = visible[-min(21, vlen) :]
    ext_high_21 = (
        float(max(float(win21.max()) / float(win21[-1]) - 1.0, 0.0))
        if len(win21) >= 5 and float(win21.max()) > 0.0
        else np.nan
    )
    rets10 = log_diffs[-min(10, len(log_diffs)) :]
    neg_day_10d = float((rets10 < 0.0).mean()) if len(rets10) >= 5 else np.nan

    r_1m = _pct_ret_n(clean, 21)
    r_3m = _pct_ret_n(clean, 63)
    r_4m = _pct_ret_n(clean, 84)
    r_6m = _pct_ret_n(clean, 126)
    r_10d = _pct_ret_n(clean, 10)
    r_5d = _pct_ret_n(clean, 5)
    r2_3m = _r_squared_window(clean, 63)
    r2_4m = _r_squared_window(clean, 84)
    r2_6m = _r_squared_window(clean, 126)
    vol20 = _ann_vol_pct(clean, 20)
    vol60 = _ann_vol_pct(clean, 60)

    r3m_abs = abs(r_3m) if np.isfinite(r_3m) else 0.0
    vol20_z = vol20 if np.isfinite(vol20) else 0.0
    chop_ratio = float(vol20_z / (r3m_abs + 0.05))

    ema_accel = (
        ema_slope3 - ema_slope10
        if np.isfinite(ema_slope3) and np.isfinite(ema_slope10)
        else np.nan
    )

    return {
        # Production alive_pullback_v5 core & segment columns
        "SEG_RET_0_3": _seg_ret_numpy(visible, 3, 0),
        "SEG_RET_3_5": _seg_ret_numpy(visible, 5, 3),
        "SEG_RET_5_10": _seg_ret_numpy(visible, 10, 5),
        "SEG_RET_10_21": _seg_ret_numpy(visible, 21, 10),
        "SEG_RET_21_63": seg_ret_21_63,
        "SEG_RET_0_5": seg0_5,
        "SEG_RET_5_21": seg5_21,
        "SEG_SLOPE_0_5": _seg_slope_numpy(visible, 5, 0),
        "SEG_SLOPE_5_21": _seg_slope_numpy(visible, 21, 5),
        "SEG_SLOPE_21_63": _seg_slope_numpy(visible, 63, 21),
        "SEG_VOL_0_5": _seg_vol_numpy(visible, 5, 0),
        "SEG_VOL_5_21": _seg_vol_numpy(visible, 21, 5),
        "SEG_VOL_21_63": _seg_vol_numpy(visible, 63, 21),
        "PRIOR_SUPPORT_SIGN": (
            1.0
            if np.isfinite(seg_ret_21_63) and seg_ret_21_63 > 0.0
            else (0.0 if np.isfinite(seg_ret_21_63) else np.nan)
        ),
        "MID_DIP_RECOVERY": mid_dip_rec,
        "STALE_AFTER_RUN": stale_after_run,
        "RECENT_UP_DAYS_5D": recent_up_5d,
        "RECENT_JUMP_SHARE_5D": recent_jump_5d,
        "TREND_EFFICIENCY_REWARD_15D": max(te15, 0.0) if np.isfinite(te15) else np.nan,
        # Returns, smoothness & realized volatility across 1M / 3M / 4M / 6M
        "R_5D": r_5d,
        "R_10D": r_10d,
        "R_1M": r_1m,
        "R_3M": r_3m,
        "R_4M": r_4m,
        "R_6M": r_6m,
        "R2_3M": r2_3m,
        "R2_4M": r2_4m,
        "R2_6M": r2_6m,
        "Vol20_Ann": vol20,
        "Vol60_Ann": vol60,
        "MaxDD_Pct": maxdd_3m,
        "MaxDD_3M": maxdd_3m,
        "MaxDD_6M": maxdd_6m,
        # Legacy sparse v4.7 & extended hypothesis features
        "R_3D_LOG": r3,
        "R_5D_LOG": r5_log,
        "R_10D_LOG": r10_log,
        "R_21D_LOG": r21_log,
        "LOG_SLOPE_10D": slope10,
        "LOG_SLOPE_15D": slope15,
        "LOG_SLOPE_21D": slope21,
        "TREND_R2_10D": r2_10,
        "TREND_R2_15D": r2_15,
        "TREND_R2_21D": r2_21,
        "TREND_QUALITY_10D": slope10 * r2_10 if np.isfinite(slope10) and np.isfinite(r2_10) else np.nan,
        "TREND_QUALITY_15D": slope15 * r2_15 if np.isfinite(slope15) and np.isfinite(r2_15) else np.nan,
        "TREND_QUALITY_21D": slope21 * r2_21 if np.isfinite(slope21) and np.isfinite(r2_21) else np.nan,
        "RECOVERY_3D_VS_PRIOR7": r3 / 3.0 - prior7 if np.isfinite(r3) and np.isfinite(prior7) else np.nan,
        "EMA20_SLOPE_3D": ema_slope3,
        "EMA20_SLOPE_10D": ema_slope10,
        "EMA20_ACCEL_3D_VS_10D": ema_accel,
        "EMA20_CURV_20D": ema_curvature20,
        "PRICE_VS_EMA20": price_vs_ema20,
        "PRICE_VS_EMA50": price_vs_ema50,
        "AboveEMA50": price_vs_ema50,
        "UNDER_EMA20_DEPTH": under_depth,
        "UNDER_EMA20_DAYS": float(under_days),
        "UNDER_EMA20_STREAK": float(under_streak),
        "DOWN_STREAK_5D": float(down_streak),
        "UP_STREAK_5D": float(up_streak),
        "TREND_EFFICIENCY_10D": te10,
        "TREND_EFFICIENCY_15D": te15,
        "TREND_EFFICIENCY_20D": te20,
        "TREND_INEFFICIENCY_15D": max(0.2 - te15, 0.0) if np.isfinite(te15) else np.nan,
        "DOWNSIDE_RMS_10D": drms10,
        "DOWNSIDE_RMS_20D": drms20,
        "UPSIDE_RMS_20D": urms20,
        "VOL_ASYMMETRY_20D": urms20 - drms20 if np.isfinite(urms20) and np.isfinite(drms20) else np.nan,
        "WORST_LOG_RETURN_20D": worst20,
        "POST_SPIKE_STALL": _post_spike_stall_numpy(visible, min(window_days, vlen)),
        "STALE_AGE": stale,
        "DD_RECOVERY": _recovery_from_dd_numpy(visible),
        "RANGE_COMPRESSION_20D": _range_compression_numpy(visible, 20),
        "JUMP_DISCONTINUITY_3M": _jump_discontinuity_numpy(visible, 63),
        "RECENT_3D_VS_21D_TREND": r3 / 3.0 - slope21 if np.isfinite(r3) and np.isfinite(slope21) else np.nan,
        "SLOPE_ACCEL_10_21": slope10 - slope21 if np.isfinite(slope10) and np.isfinite(slope21) else np.nan,
        "EXT_FROM_HIGH_21": ext_high_21,
        "NEG_DAY_FRAC_10D": neg_day_10d,
        "CHOP_RATIO": chop_ratio,
    }


def check_eligibility_at_asofs(
    ticker: str,
    df: pd.DataFrame,
    asofs: Sequence[pd.Timestamp],
    *,
    is_leveraged_inverse: bool = False,
) -> np.ndarray:
    """Vectorized exact replica of ``UniverseSimulator.get_valid_universe(asof, [ticker])``."""
    n_asofs = len(asofs)
    out = np.zeros(n_asofs, dtype=bool)
    if is_leveraged_inverse or df is None or df.empty or n_asofs == 0:
        return out

    df_s = df.sort_index()
    idx_ns = df_s.index.asi8
    asof_ns = pd.DatetimeIndex(asofs).asi8

    locs = np.searchsorted(idx_ns, asof_ns, side="right") - 1
    valid_loc = locs >= 0
    if not valid_loc.any():
        return out

    # UniverseSimulator: if date not in df.index, (date - found_date).days > 5 -> skip.
    # Timestamps are normalized midnight dates, so calendar-day diff <= 5 is exact <= 5*86400s.
    found_ns = idx_ns[np.maximum(locs, 0)]
    not_stale = (asof_ns - found_ns) <= _FIVE_DAYS_NS
    cand = valid_loc & not_stale
    if not cand.any():
        return out

    u = str(ticker).upper().strip()
    if u.endswith((".KS", ".KQ", ".HK", ".T")):
        return cand & ((locs + 1) >= MIN_BARS_BYPASS_MARKETS)

    # US numeric screen (requires loc >= 200)
    cand &= locs >= MIN_BARS_US
    if not cand.any():
        return out

    closes = df_s["Close"].to_numpy(dtype=np.float64)
    vols = df_s["Volume"].to_numpy(dtype=np.float64)

    # Precompute rolling sums via cumulative sums where NaN-free; else slice per candidate
    has_nan = np.isnan(closes).any() or np.isnan(vols).any()
    if not has_nan:
        csum_c = np.concatenate(([0.0], np.cumsum(closes)))
        csum_v = np.concatenate(([0.0], np.cumsum(vols)))

    for i in np.flatnonzero(cand):
        loc = int(locs[i])
        cp = float(closes[loc])
        if not (cp >= 10.0):
            continue
        if not has_nan:
            avg_vol = (csum_v[loc + 1] - csum_v[loc - 62]) / 63.0
        else:
            avg_vol = float(np.mean(vols[loc - 62 : loc + 1]))
        if not (avg_vol >= 300_000.0):
            continue

        pq = float(closes[loc - 63])
        if pq == 0.0 or not ((cp / pq - 1.0) > 0.0):
            continue

        ph = float(closes[loc - 126])
        if ph == 0.0 or not ((cp / ph - 1.0) > 0.0):
            continue

        if not has_nan:
            sma50 = (csum_c[loc + 1] - csum_c[loc - 49]) / 50.0
            sma200 = (csum_c[loc + 1] - csum_c[loc - 199]) / 200.0
        else:
            sma50 = float(np.mean(closes[loc - 49 : loc + 1]))
            sma200 = float(np.mean(closes[loc - 199 : loc + 1]))

        if cp < sma50 or cp < sma200:
            continue
        out[i] = True

    return out


def _repair_zero_hl(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Repair ``(High == 0) & (Low == 0)`` bars using prior bar (mirrors ``evaluate_tradeability``)."""
    h_fix = high.copy()
    l_fix = low.copy()
    if len(close) < 2:
        return h_fix, l_fix
    invalid = np.zeros(len(close), dtype=bool)
    invalid[1:] = (
        (high[1:] == 0.0)
        & (low[1:] == 0.0)
        & (close[:-1] > 0.0)
        & (high[:-1] > 0.0)
        & (low[:-1] > 0.0)
    )
    if invalid.any():
        idx = np.flatnonzero(invalid)
        h_fix[idx] = high[idx - 1]
        l_fix[idx] = low[idx - 1]
    return h_fix, l_fix


def _fast_fx_lookup(fx_series: Optional[pd.Series], target_dates_ns: np.ndarray) -> np.ndarray:
    """Vectorized as-of ffill lookup matching ``currency.fx_rate_to_krw``."""
    out = np.ones(len(target_dates_ns), dtype=np.float64)
    if fx_series is None or fx_series.empty or len(target_dates_ns) == 0:
        return out
    fx_s = fx_series.sort_index()
    fx_ns = fx_s.index.asi8
    fx_vals = fx_s.to_numpy(dtype=np.float64)
    pos = np.searchsorted(fx_ns, target_dates_ns, side="right") - 1
    valid = pos >= 0
    if valid.any():
        rates = fx_vals[pos[valid]]
        good = np.isfinite(rates) & (rates > 0.0)
        valid_idx = np.flatnonzero(valid)
        out[valid_idx[good]] = rates[good]
    return out


def _select_region_fx(
    ticker: str,
    fx_usdkrw: Optional[pd.Series],
    fx_jpykrw: Optional[pd.Series],
    fx_hkdkrw: Optional[pd.Series],
) -> Optional[pd.Series]:
    reg = symbol_region(ticker)
    if reg == "KOR":
        return None
    if reg == "JPN":
        return fx_jpykrw
    if reg == "HKG":
        return fx_hkdkrw
    return fx_usdkrw


def compute_voo_forward_table(
    voo_df: pd.DataFrame,
    asofs: Sequence[pd.Timestamp],
    fx_usdkrw: Optional[pd.Series],
    *,
    horizons: Sequence[int] = (10, 20, 40, 60),
) -> pd.DataFrame:
    """Compute VOO benchmark forward returns (t+1 Open -> t+h Close, KRW & USD) per ``asof``."""
    idx_pd = pd.DatetimeIndex(asofs)
    cols = {}
    for h in horizons:
        cols[f"voo_fwd_ret_{h}d"] = np.full(len(idx_pd), np.nan, dtype=np.float64)
        cols[f"voo_fwd_ret_local_{h}d"] = np.full(len(idx_pd), np.nan, dtype=np.float64)
    if voo_df is None or voo_df.empty or len(idx_pd) == 0:
        return pd.DataFrame(cols, index=idx_pd)

    vdf = voo_df.sort_index()
    v_ns = vdf.index.asi8
    opens = vdf["Open"].to_numpy(dtype=np.float64)
    closes = vdf["Close"].to_numpy(dtype=np.float64)
    fx_at_bar = _fast_fx_lookup(fx_usdkrw, v_ns)

    asof_ns = idx_pd.asi8
    entry_locs = np.searchsorted(v_ns, asof_ns, side="right")

    for i, e_idx in enumerate(entry_locs):
        e_idx = int(e_idx)
        t_idx = e_idx - 1
        if t_idx < 0 or e_idx >= len(vdf):
            continue
        e_open = float(opens[e_idx])
        e_fx = float(fx_at_bar[e_idx])
        if not np.isfinite(e_open) or e_open <= 0.0:
            continue
        for h in horizons:
            end_idx = min(t_idx + int(h), len(vdf) - 1)
            c_end = float(closes[end_idx])
            fx_end = float(fx_at_bar[end_idx])
            if np.isfinite(c_end) and c_end > 0.0:
                cols[f"voo_fwd_ret_local_{h}d"][i] = c_end / e_open - 1.0
                cols[f"voo_fwd_ret_{h}d"][i] = (c_end * fx_end) / (e_open * e_fx) - 1.0

    return pd.DataFrame(cols, index=idx_pd)


def _prepare_bday_krw(
    s_raw: pd.Series, fx_series: Optional[pd.Series]
) -> Tuple[Optional[pd.Series], Optional[np.ndarray], Optional[np.ndarray], Optional[pd.Timestamp]]:
    """Precompute KRW B-day series for fast slicing when ``asof >= first_fx_date``."""
    if s_raw.empty:
        return None, None, None, None
    first_fx_ts: Optional[pd.Timestamp] = None
    if fx_series is not None and not fx_series.empty:
        fx_aligned = fx_series.reindex(s_raw.index).ffill()
        if fx_aligned.notna().any():
            first_fx_ts = fx_aligned.first_valid_index()
            s_krw = (s_raw * fx_aligned).dropna()
        else:
            s_krw = s_raw
    else:
        s_krw = s_raw

    if s_krw.empty:
        return None, None, None, first_fx_ts

    work = s_krw.astype(float).where(lambda x: x > 0.0)
    fv = work.first_valid_index()
    lv = work.last_valid_index()
    if fv is None or lv is None:
        return None, None, None, first_fx_ts

    bday_idx = pd.date_range(fv, lv, freq="B")
    bday_s = work.loc[fv:lv].reindex(bday_idx).ffill()
    valid_real_ns = work.dropna().index.asi8
    bday_ns = bday_s.index.asi8
    bday_vals = bday_s.to_numpy(dtype=np.float64)
    return work, valid_real_ns, bday_ns, bday_vals  # type: ignore[return-value]


def extract_symbol_panel_rows(
    ticker: str,
    df: pd.DataFrame,
    asofs: Sequence[pd.Timestamp],
    *,
    fx_usdkrw: Optional[pd.Series] = None,
    fx_jpykrw: Optional[pd.Series] = None,
    fx_hkdkrw: Optional[pd.Series] = None,
    voo_fwd: Optional[pd.DataFrame] = None,
    is_leveraged_inverse: bool = False,
    require_universe_eligible: bool = True,
) -> pd.DataFrame:
    """Extract ``(asof, ticker)`` feature + tradeability + forward-target rows for one symbol."""
    if is_leveraged_inverse or df is None or df.empty or len(asofs) == 0:
        return pd.DataFrame()

    df_s = df.sort_index()
    if not isinstance(df_s.index, pd.DatetimeIndex):
        df_s = df_s.copy()
        df_s.index = pd.to_datetime(df_s.index)
        df_s = df_s.sort_index()

    asof_idx = pd.DatetimeIndex(asofs)
    if require_universe_eligible:
        elig_mask = check_eligibility_at_asofs(
            ticker, df_s, asof_idx, is_leveraged_inverse=False
        )
        cand_indices = np.flatnonzero(elig_mask)
        if len(cand_indices) == 0:
            return pd.DataFrame()
    else:
        cand_indices = np.arange(len(asof_idx), dtype=int)

    # Precompute OHLC arrays and zero-glitch repaired High/Low for Tradeability & Forward MAE/MFE
    has_ohlc_cols = all(c in df_s.columns for c in ("Open", "High", "Low", "Close"))
    if not has_ohlc_cols:
        return pd.DataFrame()

    df_ns = df_s.index.asi8
    opens = df_s["Open"].to_numpy(dtype=np.float64)
    highs = df_s["High"].to_numpy(dtype=np.float64)
    lows = df_s["Low"].to_numpy(dtype=np.float64)
    closes = df_s["Close"].to_numpy(dtype=np.float64)
    high_fix, low_fix = _repair_zero_hl(highs, lows, closes)

    # Fast tradeability arrays when High/Low/Close contain no NaNs; fallback to exact method otherwise
    hlc_clean = not (np.isnan(highs).any() or np.isnan(lows).any() or np.isnan(closes).any())
    if hlc_clean and len(closes) >= 63:
        prev_c = np.empty_like(closes)
        prev_c[0] = np.nan
        prev_c[1:] = closes[:-1]
        tr = np.maximum(
            high_fix - low_fix,
            np.maximum(np.abs(high_fix - prev_c), np.abs(low_fix - prev_c)),
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            tr_vol = tr / prev_c
        tr_hit = (tr_vol > 0.30).astype(np.int32)
        tr_hit[0] = 0
        csum_tr = np.concatenate(([0], np.cumsum(tr_hit)))

        med3 = pd.Series(closes).rolling(window=3, min_periods=3).median().to_numpy(dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            dd_risk = low_fix / med3 - 1.0
        dd_hit = (dd_risk < -0.07).astype(np.int32)
        dd_hit[:2] = 0
        csum_dd = np.concatenate(([0], np.cumsum(dd_hit)))
    else:
        csum_tr = None
        csum_dd = None

    # Precompute KRW series & FX at bar dates
    fx_reg = _select_region_fx(ticker, fx_usdkrw, fx_jpykrw, fx_hkdkrw)
    fx_at_bar = _fast_fx_lookup(fx_reg, df_ns)

    price_col = "Adj Close" if "Adj Close" in df_s.columns else "Close"
    s_raw = df_s[price_col].dropna().astype(float)
    first_fx_aligned_ts: Optional[pd.Timestamp] = None
    if fx_reg is not None and not fx_reg.empty:
        fx_al = fx_reg.reindex(s_raw.index).ffill()
        if fx_al.notna().any():
            first_fx_aligned_ts = fx_al.first_valid_index()
    work_s, valid_real_ns, bday_ns, bday_vals = _prepare_bday_krw(s_raw, fx_reg)

    voo_lookup: Optional[pd.DataFrame] = None
    if voo_fwd is not None and not voo_fwd.empty:
        voo_lookup = voo_fwd

    rows: List[Dict[str, Any]] = []
    asof_ns_all = asof_idx.asi8

    for ci in cand_indices:
        asof_ts = asof_idx[ci]
        asof_ns = int(asof_ns_all[ci])

        # Slice boundary in df_s: loc_t is last bar <= asof; e_idx = loc_t + 1 is first bar > asof
        e_idx = int(np.searchsorted(df_ns, asof_ns, side="right"))
        loc_t = e_idx - 1
        if loc_t < 0:
            continue

        # 1. KRW B-day series strictly <= asof (matching FMSCalculator._krw_price_series_for_fms + harmonize_calendar)
        use_fallback = (
            first_fx_aligned_ts is not None and asof_ts < first_fx_aligned_ts
        )
        if use_fallback:
            s_sub = FMSCalculator._krw_price_series_for_fms(
                ticker, df_s.iloc[: e_idx], fx_usdkrw, fx_jpykrw, fx_hkdkrw
            )
            if s_sub.empty or len(s_sub.dropna()) < 63:
                continue
            w_sub = s_sub.astype(float).where(lambda x: x > 0.0)
            fv, lv = w_sub.first_valid_index(), w_sub.last_valid_index()
            if fv is None or lv is None:
                continue
            clean_arr = w_sub.loc[fv:lv].reindex(pd.date_range(fv, lv, freq="B")).ffill().to_numpy(dtype=np.float64)
        else:
            if valid_real_ns is None or bday_ns is None or bday_vals is None or work_s is None:
                continue
            # Check raw KRW bar count <= asof >= 63 (exact FMSCalculator line 189 gate)
            n_real_krw = int(np.searchsorted(work_s.index.asi8, asof_ns, side="right"))
            if n_real_krw < 63:
                continue
            pos_real = int(np.searchsorted(valid_real_ns, asof_ns, side="right")) - 1
            if pos_real < 0:
                continue
            lv_ns = int(valid_real_ns[pos_real])
            pos_bday = int(np.searchsorted(bday_ns, lv_ns, side="right")) - 1
            if pos_bday < 62:
                continue
            clean_arr = bday_vals[: pos_bday + 1]

        # 2. Tradeability strictly <= asof
        if csum_tr is not None and csum_dd is not None and (loc_t + 1) >= 63:
            ext_cnt = int(csum_tr[loc_t + 1] - csum_tr[max(0, loc_t + 1 - 63)])
            sev_cnt = int(csum_dd[loc_t + 1] - csum_dd[max(0, loc_t + 1 - 20)])
            reasons = []
            if ext_cnt > 0:
                reasons.append(f"치명적 변동성 ({ext_cnt}일 30% 초과)")
            if sev_cnt >= 4:
                reasons.append(f"반복적 하방리스크 ({sev_cnt}일 MED3대비 -7% 미만)")
            if reasons:
                tradeable = False
                filter_status = "; ".join(reasons)
            else:
                tradeable = True
                filter_status = "정상"
        else:
            is_dq, filter_status = FMSCalculator.evaluate_tradeability(df_s.iloc[: e_idx])
            tradeable = not is_dq

        # 3. Extract all KRW features strictly <= asof
        feat_dict = _compute_features_from_bday_prefix(clean_arr, window_days=63)

        # 4. Forward targets from t+1 Open (e_idx = loc_t + 1)
        row: Dict[str, Any] = {
            "asof": asof_ts,
            "ticker": ticker,
            "region": symbol_region(ticker),
            "tradeable": bool(tradeable),
            "filter_status": filter_status,
            **feat_dict,
        }

        if e_idx < len(df_s) and np.isfinite(opens[e_idx]) and opens[e_idx] > 0.0:
            entry_open = float(opens[e_idx])
            entry_fx = float(fx_at_bar[e_idx])
            entry_krw = entry_open * entry_fx
            row["entry_date"] = df_s.index[e_idx]
            row["entry_open_local"] = entry_open
            row["post_entry_delisted_60d"] = bool((loc_t + 60) >= len(df_s))

            for h in (10, 20, 40, 60):
                end_idx = min(loc_t + h, len(df_s) - 1)
                c_end = float(closes[end_idx])
                fx_end = float(fx_at_bar[end_idx])
                if np.isfinite(c_end) and c_end > 0.0 and entry_krw > 0.0:
                    ret_loc = c_end / entry_open - 1.0
                    ret_krw = (c_end * fx_end) / entry_krw - 1.0
                else:
                    ret_loc = np.nan
                    ret_krw = np.nan
                row[f"fwd_ret_local_{h}d"] = ret_loc
                row[f"fwd_ret_{h}d"] = ret_krw

            for h in (20, 40, 60):
                r_krw = row[f"fwd_ret_{h}d"]
                if voo_lookup is not None and asof_ts in voo_lookup.index:
                    v_ret = float(voo_lookup.loc[asof_ts, f"voo_fwd_ret_{h}d"])
                    row[f"fwd_alpha_{h}d"] = (
                        r_krw - v_ret if np.isfinite(r_krw) and np.isfinite(v_ret) else np.nan
                    )
                else:
                    row[f"fwd_alpha_{h}d"] = np.nan

            end_20 = min(loc_t + 20, len(df_s) - 1)
            end_60 = min(loc_t + 60, len(df_s) - 1)
            low_slice_20 = low_fix[e_idx : end_20 + 1]
            low_slice_60 = low_fix[e_idx : end_60 + 1]
            high_slice_60 = high_fix[e_idx : end_60 + 1]
            close_slice_60 = closes[e_idx : end_60 + 1]

            min_low_20 = float(np.nanmin(low_slice_20)) if len(low_slice_20) else np.nan
            min_low_60 = float(np.nanmin(low_slice_60)) if len(low_slice_60) else np.nan
            max_high_60 = float(np.nanmax(high_slice_60)) if len(high_slice_60) else np.nan
            max_close_60 = float(np.nanmax(close_slice_60)) if len(close_slice_60) else np.nan

            stop_px = entry_open * HARD_STOP_MULT
            hit_20 = bool(np.isfinite(min_low_20) and min_low_20 <= stop_px + 1e-12)
            hit_60 = bool(np.isfinite(min_low_60) and min_low_60 <= stop_px + 1e-12)

            row["mae_low_20d"] = min_low_20 / entry_open - 1.0 if np.isfinite(min_low_20) else np.nan
            row["mae_low_60d"] = min_low_60 / entry_open - 1.0 if np.isfinite(min_low_60) else np.nan
            row["hit_hs12_20d"] = hit_20
            row["hit_hs12_60d"] = hit_60
            row["mfe_60d"] = max_high_60 / entry_open - 1.0 if np.isfinite(max_high_60) else np.nan
            row["mfe_close_60d"] = max_close_60 / entry_open - 1.0 if np.isfinite(max_close_60) else np.nan
            ret60 = row["fwd_ret_60d"]
            row["sustained_gain_60d"] = bool(
                np.isfinite(ret60) and (ret60 >= SUSTAINED_GAIN_MIN_RET) and (not hit_60)
            )
        else:
            row["entry_date"] = pd.NaT
            row["entry_open_local"] = np.nan
            row["post_entry_delisted_60d"] = False
            for h in (10, 20, 40, 60):
                row[f"fwd_ret_local_{h}d"] = np.nan
                row[f"fwd_ret_{h}d"] = np.nan
            for h in (20, 40, 60):
                row[f"fwd_alpha_{h}d"] = np.nan
            row["mae_low_20d"] = np.nan
            row["mae_low_60d"] = np.nan
            row["hit_hs12_20d"] = None
            row["hit_hs12_60d"] = None
            row["mfe_60d"] = np.nan
            row["mfe_close_60d"] = np.nan
            row["sustained_gain_60d"] = None

        rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)
