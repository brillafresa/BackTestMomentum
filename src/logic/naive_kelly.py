"""Naive Kelly score for daily accumulation budget tiers.

Production helper used by ``StrategyEngine._get_target_value`` only.
Does not replace FMS (admit / rescue / buy priority still use FMS).

Definition (no risk-free rate, no cross-asset covariance)::

    naive_kelly = mean(r_1..r_20) / var(r_1..r_20)

where ``r_i`` are the last ``window`` daily simple returns from Close
(20 trading days ≈ 1M convention shared with EMA20 / Vol20 / r1m lookbacks).

Isolation harness: ``tests/test_accum_budget_tiers.py``.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping

import numpy as np
import pandas as pd

DEFAULT_NAIVE_KELLY_WINDOW = 20


def naive_kelly_from_close(
    close: pd.Series,
    window: int = DEFAULT_NAIVE_KELLY_WINDOW,
) -> float:
    """Return mean/var of the last ``window`` daily returns, or NaN if undefined."""
    if close is None:
        return float("nan")
    s = close.dropna().astype(float)
    if len(s) < window + 1:
        return float("nan")
    rets = s.pct_change().iloc[-window:]
    if len(rets) < window or bool(rets.isna().any()):
        return float("nan")
    var = float(rets.var(ddof=1))
    mean = float(rets.mean())
    if not np.isfinite(var) or var <= 0.0 or not np.isfinite(mean):
        return float("nan")
    return mean / var


def naive_kelly_map(
    data_map: Mapping[str, pd.DataFrame],
    tickers: Iterable[str],
    window: int = DEFAULT_NAIVE_KELLY_WINDOW,
) -> pd.Series:
    """Compute Naive Kelly for each ticker; missing/invalid → NaN."""
    out: Dict[str, float] = {}
    for t in tickers:
        df = data_map.get(t)
        if df is None or df.empty or "Close" not in df.columns:
            out[str(t)] = float("nan")
        else:
            out[str(t)] = naive_kelly_from_close(df["Close"], window=window)
    return pd.Series(out, dtype=float)


def universe_naive_kelly_ranks(
    kelly_scores: pd.Series,
    universe_index: Iterable[str],
) -> pd.Series:
    """Rank Naive Kelly descending among the FMS universe index (min method)."""
    subset = kelly_scores.reindex([str(t) for t in universe_index])
    return subset.rank(ascending=False, method="min")
