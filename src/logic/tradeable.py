"""Tradeable column helpers (Momentum v5.1.0 contract).

FMS stays a pure float; tradeability is ``Tradeable`` (bool) + ``Filter_Status``.
CSV / frame cells that are NaN or unparseable fail closed to False.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def coerce_tradeable(value: Any) -> bool:
    """Parse a Tradeable cell; NaN / None / unparseable → False (fail-closed)."""
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)):
        if value != value:  # NaN
            return False
        return bool(value)
    text = str(value).strip().lower()
    if text in {"", "nan", "none", "null"}:
        return False
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    return False


def is_tradeable_in_frame(universe_fms: pd.DataFrame, ticker: str) -> bool:
    """Resolve Tradeable for ``ticker``.

    - Missing ``Tradeable`` column → True (OHLC-less / unevaluated; contract §5).
    - Missing row → False (fail-closed).
    - Present cell → :func:`coerce_tradeable`.
    """
    if universe_fms is None or universe_fms.empty:
        return False
    if "Tradeable" not in universe_fms.columns:
        return True
    if ticker not in universe_fms.index:
        return False
    return coerce_tradeable(universe_fms.loc[ticker, "Tradeable"])
